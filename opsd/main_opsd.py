import hydra
import ray
from omegaconf import OmegaConf, open_dict

from recipe.opsd.fsdp_workers import OPSDAsyncActorRolloutRefWorker
from recipe.opsd.opsd_trainer import RayOPSDTrainer
from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.config.algorithm import AlgoConfig
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.main_ppo import _build_validation_reward_config, create_rl_dataset, create_rl_sampler
from verl.trainer.ppo.reward import load_reward_manager
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import omega_conf_to_dataclass, validate_config


def load_opsd_reward_manager(config, tokenizer, num_examine: int, reward_kwargs=None):
    # The core loader already performs the narrow registry fallback. Do not
    # catch constructor ValueError here: doing so used to discard configured
    # kwargs and silently change reward behavior.
    if reward_kwargs is None:
        reward_kwargs = config.reward.get("reward_kwargs", {})
    return load_reward_manager(config, tokenizer, num_examine=num_examine, **dict(reward_kwargs))


@hydra.main(config_path="config", config_name="opsd_trainer", version_base=None)
def main(config):
    config = migrate_legacy_reward_impl(config)
    run_opsd(config)


def run_opsd(config):
    _maybe_auto_configure_sdpo(config)
    _resolve_opsd_actor_objective(config)
    _bind_opsd_actor_model_identity(config)
    _validate_opsd_runtime_config(config)
    if not ray.is_initialized():
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))


def _resolve_opsd_actor_objective(config) -> None:
    """Resolve the explicit actor objective before typed and worker validation."""

    configured = OmegaConf.select(config, "algorithm.opsd.actor_objective")
    if configured is not None:
        return
    legacy_shaping = bool(
        OmegaConf.select(config, "algorithm.opsd.advantage_shaping.enable", default=False)
    )
    with open_dict(config.algorithm.opsd):
        config.algorithm.opsd.actor_objective = (
            "grpo_advantage_reweighting" if legacy_shaping else "direct_reverse_kl"
        )


def _validate_opsd_runtime_config(config) -> AlgoConfig:
    algo_config = omega_conf_to_dataclass(config.algorithm, dataclass_type=AlgoConfig)
    opsd_config = algo_config.opsd

    if not opsd_config.enable:
        raise ValueError("recipe/opsd requires algorithm.opsd.enable=True")
    if config.actor_rollout_ref.actor.use_dynamic_bsz:
        raise NotImplementedError("OPSD does not support actor.use_dynamic_bsz yet.")
    if config.actor_rollout_ref.actor.get("use_prefix_grouper", False):
        raise NotImplementedError("OPSD prefix grouping is disabled until teacher-prefix parity is tested.")
    if config.actor_rollout_ref.model.get("use_fused_kernels", False):
        raise NotImplementedError("OPSD fused kernels are disabled until a distributed parity smoke passes.")
    if int(config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) or 1) > 1:
        raise NotImplementedError(
            "OPSD Ulysses sequence parallelism is disabled until a distributed parity smoke passes."
        )
    if opsd_config.teacher_source == "sdpo_success_rollout" and int(config.actor_rollout_ref.rollout.n) < 2:
        raise ValueError("OPSD SDPO teacher mode requires actor_rollout_ref.rollout.n >= 2.")
    if not opsd_config.text_only:
        raise NotImplementedError("OPSD currently requires algorithm.opsd.text_only=True.")
    if int(config.actor_rollout_ref.actor.ppo_epochs) != 1:
        raise ValueError("Sampled reverse-KL OPSD requires actor.ppo_epochs=1.")
    if bool(OmegaConf.select(config, "actor_rollout_ref.rollout.multi_turn.enable", default=False)):
        raise NotImplementedError(
            "OPSD multi-turn rollout masks are not yet validated; use single-turn generation."
        )
    if float(config.actor_rollout_ref.rollout.temperature) != 1.0:
        raise ValueError("OPSD generation temperature must be 1.0 for this workflow.")
    if float(config.actor_rollout_ref.rollout.get("top_p", 1.0)) != 1.0:
        raise ValueError("On-policy OPSD currently requires rollout.top_p=1.0.")
    if int(config.actor_rollout_ref.rollout.get("top_k", -1)) not in {-1, 0}:
        raise ValueError("On-policy OPSD currently requires disabled rollout top-k sampling.")

    teacher_path = OmegaConf.select(config, "actor_rollout_ref.opsd_teacher.model.path")
    if opsd_config.teacher_model in {"fixed", "separate"} and not teacher_path:
        raise ValueError(
            f"algorithm.opsd.teacher_model={opsd_config.teacher_model} requires "
            "actor_rollout_ref.opsd_teacher.model.path."
        )
    if opsd_config.teacher_model in {"fixed", "separate"}:
        if int(config.actor_rollout_ref.model.get("lora_rank", 0) or 0) > 0 or config.actor_rollout_ref.model.get(
            "lora_adapter_path"
        ):
            raise NotImplementedError("Independent OPSD teachers are not yet supported with actor LoRA.")
        if bool(OmegaConf.select(config, "actor_rollout_ref.actor.qat.enable", default=False)):
            raise NotImplementedError("Independent OPSD teachers are not yet supported with actor QAT.")
    if opsd_config.teacher_model == "separate":
        if OmegaConf.select(config, "actor_rollout_ref.opsd_teacher.optim") is None:
            raise ValueError("A separate trainable OPSD teacher requires actor_rollout_ref.opsd_teacher.optim.")
        if OmegaConf.select(config, "actor_rollout_ref.opsd_teacher.fsdp_config") is None:
            raise ValueError("A separate trainable OPSD teacher requires actor_rollout_ref.opsd_teacher.fsdp_config.")
        actor_dtype = str(config.actor_rollout_ref.actor.fsdp_config.get("dtype", "bfloat16")).lower()
        teacher_dtype = str(config.actor_rollout_ref.opsd_teacher.fsdp_config.get("dtype", "bfloat16")).lower()
        if actor_dtype in {"fp16", "float16"} or teacher_dtype in {"fp16", "float16"}:
            raise NotImplementedError("A separate OPSD teacher currently requires bf16/fp32 FSDP dtypes.")
    return algo_config


def _bind_opsd_actor_model_identity(config) -> None:
    """Bind the strict OPSD assertion to the path actually used to load the actor.

    ``actor_model_path`` is deliberately overwritten from the top-level model
    config instead of accepted as an independent Hydra assertion. This makes a
    stale or misleading duplicate value impossible before typed validation and
    worker dispatch.
    """

    actor_model_path = str(OmegaConf.select(config, "actor_rollout_ref.model.path") or "")
    with open_dict(config.algorithm.opsd.steering):
        config.algorithm.opsd.steering.actor_model_path = actor_model_path


def _validate_teacher_tokenizer_compatibility(actor_tokenizer, teacher_tokenizer) -> None:
    actor_vocab = actor_tokenizer.get_vocab()
    teacher_vocab = teacher_tokenizer.get_vocab()
    if actor_vocab != teacher_vocab:
        actor_only = sorted(set(actor_vocab) - set(teacher_vocab))[:8]
        teacher_only = sorted(set(teacher_vocab) - set(actor_vocab))[:8]
        remapped = [
            token
            for token in set(actor_vocab).intersection(teacher_vocab)
            if actor_vocab[token] != teacher_vocab[token]
        ][:8]
        raise ValueError(
            "Independent OPSD teachers require an identical tokenizer vocabulary and token-ID mapping. "
            f"actor_only={actor_only}, teacher_only={teacher_only}, remapped={remapped}."
        )

    special_id_names = ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")
    mismatches = {
        name: (getattr(actor_tokenizer, name, None), getattr(teacher_tokenizer, name, None))
        for name in special_id_names
        if getattr(actor_tokenizer, name, None) != getattr(teacher_tokenizer, name, None)
    }
    if mismatches:
        raise ValueError(f"Actor/teacher tokenizer special-token IDs must match exactly: {mismatches}.")


def _maybe_auto_configure_sdpo(config) -> None:
    teacher_source = OmegaConf.select(config, "algorithm.opsd.teacher_source")
    if teacher_source != "sdpo_success_rollout":
        return

    data_max_prompt_length = int(config.data.max_prompt_length)
    data_max_response_length = int(config.data.max_response_length)
    conditioning_mode = OmegaConf.select(config, "algorithm.opsd.sdpo_conditioning_mode", default="prompt_append")

    if conditioning_mode == "steering":
        # Steering never changes the token sequence. The teacher receives the exact actor
        # input_ids/attention_mask/position_ids, so retaining prompt-append's extra response-
        # length allowance would silently double the intended log-prob memory budget.
        sdpo_prompt_budget = data_max_prompt_length
        sdpo_logprob_budget = data_max_prompt_length + data_max_response_length
    else:
        # Prompt-append SDPO appends a successful rollout to the original prompt, so the
        # teacher-conditioned prompt can grow to roughly prompt + response before the new
        # student response is added.
        sdpo_prompt_budget = data_max_prompt_length + data_max_response_length
        sdpo_logprob_budget = sdpo_prompt_budget + data_max_response_length

    with open_dict(config.algorithm.opsd):
        if config.algorithm.opsd.max_prompt_length is None:
            config.algorithm.opsd.max_prompt_length = sdpo_prompt_budget

    with open_dict(config.actor_rollout_ref.actor):
        current_actor_budget = config.actor_rollout_ref.actor.get("ppo_max_token_len_per_gpu", None)
        if current_actor_budget is None or int(current_actor_budget) < sdpo_logprob_budget:
            config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu = sdpo_logprob_budget

    with open_dict(config.actor_rollout_ref.rollout):
        current_logprob_budget = config.actor_rollout_ref.rollout.get("log_prob_max_token_len_per_gpu", None)
        if current_logprob_budget is None or int(current_logprob_budget) < sdpo_logprob_budget:
            config.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu = sdpo_logprob_budget

    if "ref" in config.actor_rollout_ref:
        with open_dict(config.actor_rollout_ref.ref):
            current_ref_budget = config.actor_rollout_ref.ref.get("ppo_max_token_len_per_gpu", None)
            if current_ref_budget is None or int(current_ref_budget) < sdpo_logprob_budget:
                config.actor_rollout_ref.ref.ppo_max_token_len_per_gpu = sdpo_logprob_budget

@ray.remote(num_cpus=1)
class TaskRunner:
    def run(self, config):
        from pprint import pprint

        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
        from verl.utils import hf_processor, hf_tokenizer
        from verl.utils.dataset.rl_dataset import collate_fn
        from verl.utils.fs import copy_to_local

        if not config.algorithm.opsd.enable:
            raise ValueError("recipe/opsd requires algorithm.opsd.enable=True")
        if config.actor_rollout_ref.actor.strategy not in {"fsdp", "fsdp2"}:
            raise NotImplementedError("recipe/opsd currently supports only FSDP/FSDP2 actor workers.")
        if config.trainer.get("use_legacy_worker_impl", "auto") == "disable":
            raise NotImplementedError("recipe/opsd currently requires the legacy FSDP worker implementation.")
        if need_reference_policy(config):
            raise NotImplementedError("recipe/opsd does not support KL/reference policy training yet.")
        if need_critic(config):
            raise NotImplementedError("recipe/opsd expects critic-free training (for example GRPO).")
        if config.reward.reward_model.enable:
            raise NotImplementedError("recipe/opsd currently supports only function-based verifier rewards.")

        configured_actor_path = str(config.actor_rollout_ref.model.path)
        bound_actor_path = str(config.algorithm.opsd.steering.actor_model_path or "")
        if bound_actor_path != configured_actor_path:
            raise ValueError(
                "OPSD actor model identity changed after validation: "
                f"bound={bound_actor_path!r} configured={configured_actor_path!r}"
            )

        with open_dict(config.actor_rollout_ref.actor):
            config.actor_rollout_ref.actor.opsd_teacher_model = config.algorithm.opsd.teacher_model
            config.actor_rollout_ref.actor.opsd_teacher_ema_rate = config.algorithm.opsd.teacher_ema_rate
            config.actor_rollout_ref.actor.opsd_teacher_ema_cpu_offload = config.algorithm.opsd.teacher_ema_cpu_offload

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        validate_config(config=config, use_reference_policy=False, use_critic=False)

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)
        teacher_tokenizer = tokenizer
        if config.algorithm.opsd.teacher_model in {"fixed", "separate"}:
            teacher_model_cfg = config.actor_rollout_ref.opsd_teacher.model
            teacher_local_path = copy_to_local(
                teacher_model_cfg.path, use_shm=teacher_model_cfg.get("use_shm", False)
            )
            teacher_tokenizer = hf_tokenizer(
                teacher_local_path,
                trust_remote_code=teacher_model_cfg.get("trust_remote_code", False),
            )
            _validate_teacher_tokenizer_compatibility(tokenizer, teacher_tokenizer)

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(OPSDAsyncActorRolloutRefWorker),
        }
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
        }
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            is_train=True,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        reward_fn = load_opsd_reward_manager(config, tokenizer, num_examine=0)
        val_reward_config, val_reward_kwargs = _build_validation_reward_config(config)
        val_reward_fn = load_opsd_reward_manager(
            val_reward_config,
            tokenizer,
            num_examine=1,
            reward_kwargs=val_reward_kwargs,
        )

        trainer = RayOPSDTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=RayWorkerGroup,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            teacher_tokenizer=teacher_tokenizer,
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
