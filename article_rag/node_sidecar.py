from __future__ import annotations

import argparse
import asyncio
import logging
import os
from typing import Any

import vllm
import vllm.entrypoints.cli.serve
import ray
from packaging import version
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.api_server import build_app, init_app_state
from vllm.usage.usage_lib import UsageContext
from vllm.v1.engine.async_llm import AsyncLLM

from recipe.article_rag.ask_server import ArticleRagService, build_fastapi_app
from verl.utils.device import get_visible_devices_keyword
from verl.workers.rollout.utils import run_uvicorn
from verl.workers.rollout.vllm_rollout.utils import build_cli_args_from_config

logger = logging.getLogger(__name__)

_VLLM_VERSION = version.parse(vllm.__version__)

if _VLLM_VERSION > version.parse("0.11.0"):
    from vllm.utils.argparse_utils import FlexibleArgumentParser
else:
    from vllm.utils import FlexibleArgumentParser


def _drop_cli_flag(args: list[str], flag: str, takes_value: bool = True) -> list[str]:
    filtered: list[str] = []
    idx = 0
    while idx < len(args):
        if args[idx] == flag:
            idx += 1
            if takes_value and idx < len(args):
                idx += 1
            continue
        filtered.append(args[idx])
        idx += 1
    return filtered


def _parse_vllm_cli_args(parser: FlexibleArgumentParser, args: list[str]) -> argparse.Namespace:
    try:
        return parser.parse_args(args=args)
    except SystemExit:
        compat_filtered = _drop_cli_flag(args, "--logprobs-mode", takes_value=True)
        compat_filtered = _drop_cli_flag(compat_filtered, "--logprobs_mode", takes_value=True)
        if compat_filtered != args:
            logger.warning("vLLM CLI does not support the logprobs_mode flag in this container; dropping it.")
            return parser.parse_args(args=compat_filtered)
        raise


def _default_reachable_host() -> str:
    try:
        return ray.util.get_node_ip_address()
    except Exception:
        return "127.0.0.1"


class ArticleRagNodeSidecar:
    def __init__(self, config: dict[str, Any], cuda_visible_devices: str, host: str | None = None):
        self.config = config
        self.host = host or _default_reachable_host()
        self.cuda_visible_devices = cuda_visible_devices
        self.answer_server_port: int | None = None
        self.ask_server_port: int | None = None
        self.answer_server_task = None
        self.ask_server_task = None
        self.answer_engine = None
        self._launch_lock = asyncio.Lock()
        self._services_launched = False

        if cuda_visible_devices:
            os.environ[get_visible_devices_keyword()] = cuda_visible_devices
        os.environ.setdefault("VLLM_USE_V1", "1")

    async def launch_services(self) -> None:
        async with self._launch_lock:
            if self._services_launched:
                return
            if self.answer_server_port is None:
                await self._launch_answer_server()
            if self.ask_server_port is None:
                await self._launch_ask_server()
            self._services_launched = True

    async def _launch_answer_server(self) -> None:
        answer_max_model_len = self.config.get("answer_max_model_len")
        args_dict = {
            "dtype": self.config.get("answer_dtype", "auto"),
            "tensor_parallel_size": int(self.config.get("answer_tensor_parallel_size", 1)),
            "gpu_memory_utilization": self.config.get("answer_gpu_memory_utilization", 0.85),
            "max_model_len": answer_max_model_len,
            "max_num_seqs": int(self.config.get("answer_max_num_seqs", 2)),
            "max_num_batched_tokens": int(
                self.config.get("answer_max_num_batched_tokens", answer_max_model_len or 8192)
            ),
            "enable_chunked_prefill": bool(self.config.get("answer_enable_chunked_prefill", True)),
            "enforce_eager": bool(self.config.get("answer_enforce_eager", False)),
            "disable_log_stats": True,
        }
        extra_args = self.config.get("answer_extra_args", [])
        if extra_args and not isinstance(extra_args, list):
            raise ValueError("answer_extra_args must be a list of strings.")

        server_args = ["serve", str(self.config["answer_model"])] + build_cli_args_from_config(args_dict)
        if extra_args:
            server_args.extend(str(item) for item in extra_args)

        parser = FlexibleArgumentParser(description="vLLM CLI")
        subparsers = parser.add_subparsers(required=False, dest="subparser")
        cmds = {}
        for cmd in vllm.entrypoints.cli.serve.cmd_init():
            cmd.subparser_init(subparsers).set_defaults(dispatch_function=cmd.cmd)
            cmds[cmd.name] = cmd
        args = _parse_vllm_cli_args(parser, server_args)
        args.model = args.model_tag
        if args.subparser in cmds:
            cmds[args.subparser].validate(args)

        engine_args = AsyncEngineArgs.from_cli_args(args)
        usage_context = UsageContext.OPENAI_API_SERVER
        vllm_config = engine_args.create_engine_config(usage_context=usage_context)
        self.answer_engine = AsyncLLM.from_vllm_config(vllm_config=vllm_config, usage_context=usage_context)
        import inspect

        build_app_sig = inspect.signature(build_app)
        if "supported_tasks" in build_app_sig.parameters:
            supported_tasks = await self.answer_engine.get_supported_tasks()
            app = build_app(args, supported_tasks)
        else:
            app = build_app(args)

        init_app_sig = inspect.signature(init_app_state)
        if "vllm_config" in init_app_sig.parameters:
            await init_app_state(self.answer_engine, vllm_config, app.state, args)
        elif "supported_tasks" in init_app_sig.parameters:
            supported_tasks = await self.answer_engine.get_supported_tasks()
            await init_app_state(self.answer_engine, app.state, args, supported_tasks)
        else:
            await init_app_state(self.answer_engine, app.state, args)

        self.answer_server_port, self.answer_server_task = await run_uvicorn(app, args, self.host)

    async def _launch_ask_server(self) -> None:
        service = ArticleRagService(
            checkpoint_dir=self._require_path("embedder_checkpoint_dir"),
            index_path=self._require_path("index_path"),
            corpus_path=self._require_path("corpus_path"),
            offsets_path=self._require_path("offsets_path"),
            answer_model=str(self.config["answer_model"]),
            answer_api_base=self.get_answer_api_base(),
            answer_api_key_env="",
            answer_timeout_seconds=int(self.config.get("answer_timeout_seconds", 120)),
            answer_temperature=float(self.config.get("answer_temperature", 0.0)),
            answer_max_tokens=int(self.config.get("answer_max_tokens", 512)),
            topk=int(self.config.get("topk", 1)),
            use_faiss=bool(self.config.get("ask_server_use_faiss", True)),
            faiss_gpu=bool(self.config.get("ask_server_faiss_gpu", False)),
            faiss_initial_k=int(self.config.get("ask_server_faiss_initial_k", 256)),
            faiss_max_k=int(self.config.get("ask_server_faiss_max_k", 0)),
            exact_search_max_candidates=int(self.config.get("ask_server_exact_search_max_candidates", 8192)),
            use_amp=bool(self.config.get("ask_server_use_amp", True)),
            system_prompt=str(self.config.get("answer_system_prompt", "") or ""),
            debug_logging=bool(self.config.get("debug_logging", False)),
        )
        app = build_fastapi_app(service)
        self.ask_server_port, self.ask_server_task = await run_uvicorn(app, None, self.host)

    def _require_path(self, key: str):
        value = self.config.get(key)
        if not value:
            raise ValueError(f"Missing required article RAG config key: {key}")
        from pathlib import Path

        return Path(str(value))

    def get_answer_api_base(self) -> str:
        if self.answer_server_port is None:
            raise RuntimeError("Answer server not launched.")
        return f"http://{self.host}:{self.answer_server_port}/v1"

    def get_ask_url(self) -> str:
        if self.ask_server_port is None:
            raise RuntimeError("Ask server not launched.")
        return f"http://{self.host}:{self.ask_server_port}/ask"

    async def get_service_info(self) -> dict[str, str]:
        return {
            "ask_url": self.get_ask_url(),
            "answer_api_base": self.get_answer_api_base(),
        }

    async def set_env_vars(self, env_vars: dict[str, str]) -> None:
        for key, value in env_vars.items():
            os.environ[str(key)] = str(value)

    async def close(self) -> None:
        if self.ask_server_task is not None:
            self.ask_server_task.cancel()
            try:
                await self.ask_server_task
            except BaseException:
                pass
        if self.answer_server_task is not None:
            self.answer_server_task.cancel()
            try:
                await self.answer_server_task
            except BaseException:
                pass
