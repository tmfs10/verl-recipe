import os

from omegaconf import OmegaConf

from recipe.opsd.dp_actor import OPSDDataParallelPPOActor
from verl import DataProto
from verl.single_controller.base.decorator import (
    Dispatch,
    make_nd_compute_dataproto_dispatch_fn,
    register,
)
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import fsdp_version
from verl.utils.hdfs_io import exists as path_exists
from verl.utils.profiler import DistProfiler
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker


class OPSDAsyncActorRolloutRefWorker(AsyncActorRolloutRefWorker):
    _OPSD_TEACHER_CKPT_DIR = "opsd_teacher"

    def _build_opsd_teacher_actor_module(self, actor_cfg):
        teacher_model = actor_cfg.opsd_teacher_model
        if teacher_model not in {"ema", "fixed", "separate"}:
            return None, None, None, None, None, None

        if teacher_model == "ema":
            model_cfg = self.config.model
            fsdp_cfg = self.config.actor.fsdp_config
            optim_cfg = None
        else:
            model_cfg = self.config.opsd_teacher.model
            fsdp_cfg = self.config.opsd_teacher.fsdp_config
            optim_cfg = self.config.opsd_teacher.optim if teacher_model == "separate" else None

        local_path = copy_to_local(model_cfg.path, use_shm=model_cfg.get("use_shm", False))
        override_model_config = OmegaConf.to_container(OmegaConf.create(model_cfg.get("override_config", {})))
        configured_teacher_remove_padding = model_cfg.get("use_remove_padding", None)
        use_remove_padding = (
            bool(self.config.model.get("use_remove_padding", False))
            if configured_teacher_remove_padding is None
            else bool(configured_teacher_remove_padding)
        )

        # _build_model_optimizer historically stores the tokenizer, processor,
        # generation config, and several actor build flags on the worker. Keep
        # those actor-owned values intact while using the same battle-tested
        # builder for the colocated teacher.
        actor_state_names = (
            "tokenizer",
            "processor",
            "generation_config",
            "use_orig_params",
            "_param_dtype",
            "_is_offload_param",
            "_is_offload_optimizer",
        )
        actor_state = {name: getattr(self, name) for name in actor_state_names if hasattr(self, name)}
        missing_actor_state = set(actor_state_names).difference(actor_state)

        teacher_role = "actor"
        if teacher_model in {"ema", "fixed"} and actor_cfg.opsd_teacher_ema_cpu_offload:
            teacher_role = "ref"

        try:
            (
                teacher_actor_module,
                teacher_optimizer,
                teacher_lr_scheduler,
                teacher_model_config,
            ) = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=omega_conf_to_dataclass(fsdp_cfg),
                optim_config=optim_cfg,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=False,
                enable_gradient_checkpointing=model_cfg.get("enable_gradient_checkpointing", False),
                trust_remote_code=model_cfg.get("trust_remote_code", False),
                use_liger=model_cfg.get("use_liger", False),
                role=teacher_role,
                enable_activation_offload=model_cfg.get("enable_activation_offload", False),
                use_prefix_grouper=False,
                use_tiled_mlp=False,
            )
            teacher_processing_class = self.processor if self.processor is not None else self.tokenizer
        finally:
            for name, value in actor_state.items():
                setattr(self, name, value)
            for name in missing_actor_state:
                if hasattr(self, name):
                    delattr(self, name)

        actor_param_ids = {id(param) for param in self.actor_module_fsdp.parameters()}
        teacher_param_ids = {id(param) for param in teacher_actor_module.parameters()}
        shared_parameter_objects = bool(actor_param_ids.intersection(teacher_param_ids))

        if teacher_model == "separate":
            teacher_actor_module.train()
            if teacher_optimizer is None or teacher_lr_scheduler is None:
                raise RuntimeError("Separate OPSD teacher construction did not produce an optimizer and scheduler.")
            if shared_parameter_objects:
                raise RuntimeError("Separate OPSD teacher unexpectedly shares parameter objects with the actor.")
        else:
            teacher_actor_module.eval()
            for param in teacher_actor_module.parameters():
                param.requires_grad_(False)

        if self.rank == 0:
            print(
                "[OPSD_TEACHER_INIT] "
                f"mode={teacher_model} "
                f"actor_path={self.config.model.path} teacher_path={model_cfg.path} "
                f"actor_model_type={getattr(self.actor_model_config, 'model_type', None)} "
                f"teacher_model_type={getattr(teacher_model_config, 'model_type', None)} "
                f"shared_parameter_objects={int(shared_parameter_objects)} "
                f"actor_use_remove_padding={int(bool(self.config.model.get('use_remove_padding', False)))} "
                f"teacher_use_remove_padding={int(use_remove_padding)}"
            )

        return (
            teacher_actor_module,
            teacher_optimizer,
            teacher_lr_scheduler,
            teacher_model_config,
            teacher_processing_class,
            use_remove_padding,
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        if not self._is_actor:
            return

        actor_cfg = omega_conf_to_dataclass(self.config.actor)
        (
            teacher_actor_module,
            teacher_optimizer,
            teacher_lr_scheduler,
            self.opsd_teacher_model_config,
            teacher_processing_class,
            teacher_use_remove_padding,
        ) = self._build_opsd_teacher_actor_module(actor_cfg)
        self.actor = OPSDDataParallelPPOActor(
            config=actor_cfg,
            actor_module=self.actor_module_fsdp,
            actor_optimizer=self.actor_optimizer,
            teacher_actor_module=teacher_actor_module,
            teacher_optimizer=teacher_optimizer,
            teacher_lr_scheduler=teacher_lr_scheduler,
            teacher_use_remove_padding=teacher_use_remove_padding,
        )

        self.opsd_teacher_checkpoint_manager = None
        if teacher_actor_module is None:
            return

        if actor_cfg.opsd_teacher_model == "separate":
            checkpoint_contents = OmegaConf.create(
                {
                    "load_contents": ["model", "optimizer", "extra"],
                    "save_contents": ["model", "optimizer", "extra"],
                }
            )
        else:
            checkpoint_contents = OmegaConf.create({"load_contents": ["model"], "save_contents": ["model"]})
        teacher_model_cfg = (
            self.config.model if actor_cfg.opsd_teacher_model == "ema" else self.config.opsd_teacher.model
        )
        self.opsd_teacher_checkpoint_manager = FSDPCheckpointManager(
            model=teacher_actor_module,
            optimizer=teacher_optimizer,
            lr_scheduler=teacher_lr_scheduler,
            processing_class=teacher_processing_class,
            checkpoint_config=checkpoint_contents,
            trust_remote_code=teacher_model_cfg.get("trust_remote_code", False),
        )

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="blue", role="opsd_teacher_compute_log_prob")
    def compute_opsd_teacher_log_prob(self, data: DataProto):
        """Compute conditioned log probabilities with the independent teacher."""

        assert self._is_actor
        if self.actor.teacher_actor_module is None:
            raise RuntimeError("compute_opsd_teacher_log_prob requires an EMA, fixed, or separate teacher module.")

        self.actor._ensure_teacher_initialized()
        data.meta_info["micro_batch_size"] = self.config.rollout.log_prob_micro_batch_size_per_gpu
        data.meta_info["max_token_len"] = self.config.rollout.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature
        data.meta_info.setdefault("pad_token_id", self.tokenizer.pad_token_id)
        dp_group = self._get_data_parallel_group()

        with self.ulysses_sharding_manager:
            data = data.to("cpu")
            outputs = self.actor.compute_log_prob(
                data=data,
                calculate_entropy=False,
                dp_group=dp_group,
                same_micro_num_in_dp=True,
                actor_module=self.actor.teacher_actor_module,
                use_remove_padding=self.actor.teacher_use_remove_padding,
            )
            output = DataProto.from_dict(
                tensors={"old_log_probs": outputs["log_probs"]},
                meta_info={"temperature": self.config.rollout.temperature},
            )

        output = output.to("cpu")
        teacher_module = self.actor.teacher_actor_module
        if self.world_size > 1:
            teacher_fsdp_version = fsdp_version(teacher_module)
            if teacher_fsdp_version == 1:
                teacher_module._handle.reshard(True)
            elif teacher_fsdp_version == 2:
                teacher_module.reshard()
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        super().save_checkpoint(
            local_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            max_ckpt_to_keep=max_ckpt_to_keep,
        )
        if not self._is_actor or self.opsd_teacher_checkpoint_manager is None:
            return

        self.actor._ensure_teacher_initialized()
        teacher_local_path = os.path.join(local_path, self._OPSD_TEACHER_CKPT_DIR)
        self.opsd_teacher_checkpoint_manager.save_checkpoint(
            local_path=teacher_local_path,
            hdfs_path=None if hdfs_path is None else os.path.join(hdfs_path, self._OPSD_TEACHER_CKPT_DIR),
            global_step=global_step,
            max_ckpt_to_keep=max_ckpt_to_keep,
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        super().load_checkpoint(local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)
        if local_path is None or not self._is_actor or self.opsd_teacher_checkpoint_manager is None:
            return

        teacher_local_path = os.path.join(local_path, self._OPSD_TEACHER_CKPT_DIR)
        teacher_hdfs_path = None if hdfs_path is None else os.path.join(hdfs_path, self._OPSD_TEACHER_CKPT_DIR)
        teacher_path = teacher_hdfs_path or teacher_local_path
        if not path_exists(teacher_path):
            raise ValueError(
                f"OPSD teacher checkpoint not found under {teacher_path}. Exact resume requires the saved "
                "EMA/fixed/separate teacher snapshot (and optimizer state for a separate teacher)."
            )

        self.opsd_teacher_checkpoint_manager.load_checkpoint(
            local_path=teacher_local_path,
            hdfs_path=teacher_hdfs_path,
            del_local_after_load=del_local_after_load,
        )
        self.actor.mark_teacher_initialized()
