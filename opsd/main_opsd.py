import hydra
import ray
from omegaconf import OmegaConf, open_dict

from recipe.opsd.fsdp_workers import OPSDAsyncActorRolloutRefWorker
from recipe.opsd.opsd_trainer import RayOPSDTrainer
from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
from verl.trainer.ppo.reward import get_custom_reward_fn, load_reward_manager
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager.registry import get_reward_manager_cls as get_legacy_reward_manager_cls


def load_opsd_reward_manager(config, tokenizer, num_examine: int):
    try:
        return load_reward_manager(config, tokenizer, num_examine=num_examine)
    except ValueError as exc:
        reward_manager_cfg = config.reward.reward_manager
        if reward_manager_cfg.source != "register":
            raise

        reward_manager_cls = get_legacy_reward_manager_cls(reward_manager_cfg.name)
        compute_score = get_custom_reward_fn(config) or default_compute_score
        return reward_manager_cls(
            tokenizer=tokenizer,
            num_examine=num_examine,
            compute_score=compute_score,
            reward_fn_key=config.data.reward_fn_key,
        )


@hydra.main(config_path="config", config_name="opsd_trainer", version_base=None)
def main(config):
    config = migrate_legacy_reward_impl(config)
    run_opsd(config)


def run_opsd(config):
    if not ray.is_initialized():
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))


def _maybe_auto_configure_sdpo(config) -> None:
    teacher_source = OmegaConf.select(config, "algorithm.opsd.teacher_source")
    if teacher_source != "sdpo_success_rollout":
        return

    data_max_prompt_length = int(config.data.max_prompt_length)
    data_max_response_length = int(config.data.max_response_length)

    # SDPO appends a successful rollout to the original prompt, so the teacher-conditioned
    # prompt can grow to roughly prompt + response before the new student response is added.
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

        with open_dict(config.actor_rollout_ref.actor):
            config.actor_rollout_ref.actor.opsd_teacher_model = config.algorithm.opsd.teacher_model
            config.actor_rollout_ref.actor.opsd_teacher_ema_rate = config.algorithm.opsd.teacher_ema_rate
            config.actor_rollout_ref.actor.opsd_teacher_ema_cpu_offload = config.algorithm.opsd.teacher_ema_cpu_offload

        _maybe_auto_configure_sdpo(config)
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        validate_config(config=config, use_reference_policy=False, use_critic=False)

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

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
        val_reward_fn = load_opsd_reward_manager(config, tokenizer, num_examine=1)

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
        )
        trainer.init_workers()
        trainer.fit()


if __name__ == "__main__":
    main()
