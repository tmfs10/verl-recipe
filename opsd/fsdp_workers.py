import os

from recipe.opsd.dp_actor import OPSDDataParallelPPOActor
from omegaconf import OmegaConf
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.fs import copy_to_local
from verl.utils.hdfs_io import exists as path_exists
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker


class OPSDAsyncActorRolloutRefWorker(AsyncActorRolloutRefWorker):
    _OPSD_TEACHER_CKPT_DIR = "opsd_teacher"

    def _build_opsd_teacher_actor_module(self, actor_cfg):
        if actor_cfg.opsd_teacher_model not in {"ema", "fixed"}:
            return None

        override_model_config = OmegaConf.to_container(OmegaConf.create(self.config.model.get("override_config", {})))
        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_shm = self.config.model.get("use_shm", False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)
        local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
        tiled_mlp_config = self.config.model.get("tiled_mlp", {})
        teacher_actor_module = self._build_model_optimizer(
            model_path=local_path,
            fsdp_config=omega_conf_to_dataclass(self.config.actor.fsdp_config),
            optim_config=None,
            override_model_config=override_model_config,
            use_remove_padding=use_remove_padding,
            use_fused_kernels=use_fused_kernels,
            enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
            trust_remote_code=self.config.model.get("trust_remote_code", False),
            use_liger=self.config.model.get("use_liger", False),
            role="ref" if actor_cfg.opsd_teacher_ema_cpu_offload else "actor",
            enable_activation_offload=self.config.model.get("enable_activation_offload", False),
            use_prefix_grouper=self.config.actor.get("use_prefix_grouper", False),
            use_tiled_mlp=tiled_mlp_config.get("enabled", False),
            tiled_mlp_shards=tiled_mlp_config.get("num_shards", 4),
        )[0]
        teacher_actor_module.eval()
        for param in teacher_actor_module.parameters():
            param.requires_grad_(False)
        return teacher_actor_module

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        if self._is_actor:
            actor_cfg = omega_conf_to_dataclass(self.config.actor)
            teacher_actor_module = self._build_opsd_teacher_actor_module(actor_cfg)
            self.actor = OPSDDataParallelPPOActor(
                config=actor_cfg,
                actor_module=self.actor_module_fsdp,
                actor_optimizer=self.actor_optimizer,
                teacher_actor_module=teacher_actor_module,
            )
            self.opsd_teacher_checkpoint_manager = None
            if teacher_actor_module is not None:
                checkpoint_contents = OmegaConf.create({"load_contents": ["model"], "save_contents": ["model"]})
                self.opsd_teacher_checkpoint_manager = FSDPCheckpointManager(
                    model=teacher_actor_module,
                    optimizer=None,
                    lr_scheduler=None,
                    processing_class=self.processor if self.processor is not None else self.tokenizer,
                    checkpoint_config=checkpoint_contents,
                    trust_remote_code=self.config.model.get("trust_remote_code", False),
                )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        super().save_checkpoint(local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)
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

        if path_exists(teacher_path):
            self.opsd_teacher_checkpoint_manager.load_checkpoint(
                local_path=teacher_local_path,
                hdfs_path=teacher_hdfs_path,
                del_local_after_load=del_local_after_load,
            )
            self.actor.mark_teacher_initialized()
            return

        if self.config.actor.opsd_teacher_model == "fixed":
            raise ValueError(
                f"Fixed OPSD teacher checkpoint not found under {teacher_path}. "
                "A real fixed-teacher resume requires the saved teacher snapshot."
            )
