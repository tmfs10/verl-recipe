from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional
from uuid import uuid4

import requests

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.tools.search_tool import PoolMode, init_search_execution_pool
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__name__)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def strip_thinking_text(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    raw_text = text
    text = THINK_BLOCK_RE.sub("", text)
    unclosed_start = text.find("<think>")
    if unclosed_start >= 0:
        text = text[:unclosed_start]
    text = text.strip()
    if not text and "<think>" in raw_text:
        return "INSUFFICIENT_EVIDENCE"
    return text


def compact_retrieval(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {}
    document = item.get("document")
    if not isinstance(document, dict):
        document = {}
    title = str(document.get("title", ""))
    score = item.get("score")
    ticker_symbols = document.get("ticker_symbols", [])
    if not isinstance(ticker_symbols, list):
        ticker_symbols = []
    return {
        "retrieval_slot": item.get("retrieval_slot", ""),
        "article_id": document.get("article_id", ""),
        "date": document.get("date", ""),
        "score": round(float(score), 6) if isinstance(score, (int, float)) else score,
        "title": title[:120],
        "ticker_symbols": [str(ticker) for ticker in ticker_symbols[:8]],
    }


def compact_tool_payload(payload: dict[str, Any]) -> dict[str, Any]:
    retrievals = payload.get("retrievals")
    compacted_retrievals = [compact_retrieval(item) for item in retrievals] if isinstance(retrievals, list) else []
    timing_ms = payload.get("timing_ms")
    compact_timing = {}
    if isinstance(timing_ms, dict):
        for key in (
            "retrieval_method",
            "valid_candidates",
            "retrieved_count",
            "encode_ms",
            "search_ms",
            "answer_ms",
            "total_ms",
            "ticker_search_ms",
            "global_search_ms",
            "ticker_valid_candidates",
            "faiss_search_k",
            "faiss_iterations",
        ):
            if key in timing_ms:
                value = timing_ms[key]
                compact_timing[key] = round(float(value), 3) if isinstance(value, (int, float)) else value
    compacted = {
        "answer": strip_thinking_text(payload.get("answer", "")),
        "retrievals": compacted_retrievals,
        "timing_ms": compact_timing,
    }
    return compacted


def call_ask_service(
    ask_service_url: str,
    question: str,
    ticker: str,
    cutoff_date: str,
    *,
    window_start: str | None,
    window_end: str | None,
    topk: int,
    return_retrievals: bool,
    timeout: int,
) -> dict[str, Any]:
    response = requests.post(
        ask_service_url,
        json={
            "question": question,
            "ticker": ticker,
            "cutoff_date": cutoff_date,
            "window_start": window_start,
            "window_end": window_end,
            "topk": topk,
            "return_retrievals": return_retrievals,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Ask service returned non-dict payload: {type(payload).__name__}")
    return payload


class AskTool(BaseTool):
    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict: dict[str, dict[str, list[str]]] = {}

        self.ask_service_url = str(config.get("ask_service_url", "") or "")
        if not self.ask_service_url:
            raise ValueError("Configuration must include 'ask_service_url'.")

        self.num_workers = int(config.get("num_workers", 64))
        self.rate_limit = int(config.get("rate_limit", self.num_workers))
        self.timeout = int(config.get("timeout", 60))
        self.topk = int(config.get("topk", 1))
        self.return_retrievals = bool(config.get("return_retrievals", True))
        self.enable_global_rate_limit = bool(config.get("enable_global_rate_limit", True))
        self.post_tool_instruction = str(config.get("post_tool_instruction", "") or "").strip()
        self.debug_logging = bool(config.get("debug_logging", False))

        self.execution_pool = init_search_execution_pool(
            num_workers=self.num_workers,
            enable_global_rate_limit=self.enable_global_rate_limit,
            rate_limit=self.rate_limit,
            mode=PoolMode.ThreadMode,
        )

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())
        self._instance_dict[instance_id] = {
            "queries": [],
            "answers": [],
        }
        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        question = parameters.get("question", parameters.get("query"))
        ticker = parameters.get("ticker")
        cutoff_date = parameters.get("cutoff_date")
        window_start = parameters.get("window_start")
        window_end = parameters.get("window_end")

        if not isinstance(question, str) or not question.strip():
            error_text = json.dumps({"error": "Missing non-empty string parameter 'question'."}, ensure_ascii=False)
            return ToolResponse(text=error_text), 0.0, {"status": "bad_request"}
        if not isinstance(ticker, str) or not ticker.strip():
            error_text = json.dumps({"error": "Missing non-empty string parameter 'ticker'."}, ensure_ascii=False)
            return ToolResponse(text=error_text), 0.0, {"status": "bad_request"}
        if not isinstance(cutoff_date, str) or not cutoff_date.strip():
            error_text = json.dumps({"error": "Missing non-empty string parameter 'cutoff_date'."}, ensure_ascii=False)
            return ToolResponse(text=error_text), 0.0, {"status": "bad_request"}
        if window_start is not None and not isinstance(window_start, str):
            error_text = json.dumps({"error": "window_start must be a string when provided."}, ensure_ascii=False)
            return ToolResponse(text=error_text), 0.0, {"status": "bad_request"}
        if window_end is not None and not isinstance(window_end, str):
            error_text = json.dumps({"error": "window_end must be a string when provided."}, ensure_ascii=False)
            return ToolResponse(text=error_text), 0.0, {"status": "bad_request"}

        question = question.strip()
        ticker = ticker.strip().upper()
        cutoff_date = cutoff_date.strip()
        try:
            response_payload = await self.execution_pool.execute.remote(
                call_ask_service,
                self.ask_service_url,
                question,
                ticker,
                cutoff_date,
                window_start=window_start,
                window_end=window_end,
                topk=self.topk,
                return_retrievals=self.return_retrievals,
                timeout=self.timeout,
            )
        except Exception as exc:
            logger.exception("AskTool request failed")
            error_text = json.dumps({"error": f"Ask service request failed: {exc}"}, ensure_ascii=False)
            return ToolResponse(text=error_text), 0.0, {"status": "request_failed", "error": str(exc)}
        if not isinstance(response_payload, dict):
            error_text = json.dumps({"error": "Ask service request failed: empty response from execution pool."})
            return ToolResponse(text=error_text), 0.0, {"status": "request_failed", "error": "empty_response"}

        if instance_id in self._instance_dict:
            self._instance_dict[instance_id]["queries"].append(question)
            answer = response_payload.get("answer", "")
            if isinstance(answer, str):
                self._instance_dict[instance_id]["answers"].append(answer)

        retrievals = response_payload.get("retrievals")
        retrieved_count = len(retrievals) if isinstance(retrievals, list) else 0
        metrics = {
            "status": "success",
            "retrieved_count": retrieved_count,
        }
        if retrieved_count > 0:
            first_score = retrievals[0].get("score")
            if isinstance(first_score, (int, float)):
                metrics["top_score"] = float(first_score)
        timing_ms = response_payload.get("timing_ms")
        if isinstance(timing_ms, dict):
            for source_key, metric_key in (
                ("encode_ms", "article_rag_encode_ms"),
                ("search_ms", "article_rag_search_ms"),
                ("retrieve_total_ms", "article_rag_retrieve_total_ms"),
                ("answer_ms", "article_rag_answer_ms"),
                ("total_ms", "article_rag_total_ms"),
                ("valid_candidates", "article_rag_valid_candidates"),
                ("ticker_valid_candidates", "article_rag_ticker_valid_candidates"),
                ("retrieved_count", "article_rag_retrieved_count"),
                ("ticker_search_ms", "article_rag_ticker_search_ms"),
                ("global_search_ms", "article_rag_global_search_ms"),
                ("faiss_search_k", "article_rag_faiss_search_k"),
                ("faiss_iterations", "article_rag_faiss_iterations"),
            ):
                value = timing_ms.get(source_key)
                if isinstance(value, (int, float)):
                    metrics[metric_key] = float(value)
        if self.debug_logging:
            top_doc = retrievals[0].get("document", {}) if retrieved_count > 0 else {}
            logger.warning(
                "article_rag_debug tool status=success ticker=%s cutoff_date=%s retrieved_count=%d top_score=%s top_date=%s top_article_id=%s timing_ms=%s",
                ticker,
                cutoff_date,
                retrieved_count,
                metrics.get("top_score"),
                top_doc.get("date", "") if isinstance(top_doc, dict) else "",
                top_doc.get("article_id", "") if isinstance(top_doc, dict) else "",
                timing_ms,
            )

        tool_payload = compact_tool_payload(response_payload)
        if self.post_tool_instruction:
            # Put the instruction first so it survives VERL's tool-response truncation.
            tool_payload = {"post_tool_instruction": self.post_tool_instruction, **tool_payload}

        return ToolResponse(text=json.dumps(tool_payload, ensure_ascii=False)), 0.0, metrics

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]
