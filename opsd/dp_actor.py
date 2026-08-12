import logging
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

try:
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor

from recipe.opsd.opsd_loss import (
    aggregate_token_loss,
    compute_negative_sampled_reverse_kl_advantages,
    compute_sampled_reverse_kl_surrogate_token_loss,
    compute_sampled_reverse_kl_token_estimate,
    compute_teacher_is_weights,
    resolve_branch_scales,
    shape_advantages_with_centered_teacher_evidence,
)
from recipe.opsd.policy_gradient_steering import (
    sequence_balanced_policy_gradient_objective,
)
from recipe.opsd.audit import (
    BranchGradientAudit,
    append_jsonl,
    audit_is_enabled,
    build_sequence_gap_log_record,
    build_token_reverse_kl_log_record,
    gap_diagnostics_is_enabled,
    global_aggregation_info,
    parameter_probe,
    ppo_token_terms,
    token_kl_logging_is_enabled,
    summarize_sequence_gap_samples,
    validate_opsd_layout,
)
from recipe.opsd.steering import find_transformer_layers, resolve_fractional_layer_modules
from verl import DataProto
from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.utils.device import get_device_id
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.workers.actor.dp_actor import DataParallelPPOActor

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class OPSDDataParallelPPOActor(DataParallelPPOActor):
    """FSDP actor supporting reverse-KL OPSD or verifier-advantage shaping.

    ``teacher_actor_module`` is used for EMA, fixed, and independently trainable
    teachers. An ``actor`` teacher intentionally reuses ``actor_module``. The
    independent teacher may have a different architecture, provided its
    tokenizer vocabulary and token-ID mapping are identical to the actor's.
    """

    def __init__(
        self,
        config,
        actor_module,
        actor_optimizer=None,
        teacher_actor_module=None,
        teacher_optimizer=None,
        teacher_lr_scheduler=None,
        teacher_use_remove_padding: bool | None = None,
    ):
        super().__init__(config=config, actor_module=actor_module, actor_optimizer=actor_optimizer)
        self.teacher_actor_module = teacher_actor_module
        self.teacher_optimizer = teacher_optimizer
        self.teacher_lr_scheduler = teacher_lr_scheduler
        self.teacher_use_remove_padding = (
            self.use_remove_padding if teacher_use_remove_padding is None else bool(teacher_use_remove_padding)
        )

        teacher_model = self.config.get("opsd_teacher_model", "actor")
        self._teacher_initialized = teacher_actor_module is None or teacher_model in {"fixed", "separate"}
        if teacher_actor_module is not None:
            if teacher_model == "separate":
                teacher_actor_module.train()
                for param in teacher_actor_module.parameters():
                    param.requires_grad_(True)
            else:
                teacher_actor_module.eval()
                for param in teacher_actor_module.parameters():
                    param.requires_grad_(False)

    @staticmethod
    def _valid_logprob_stats(log_probs: torch.Tensor, response_mask: torch.Tensor, prefix: str) -> dict[str, float]:
        valid_mask = response_mask.bool()
        valid_log_probs = log_probs[valid_mask]
        if valid_log_probs.numel() == 0:
            return {
                f"{prefix}_token_logprob_mean": 0.0,
                f"{prefix}_token_logprob_std": 0.0,
                f"{prefix}_seq_logprob_mean": 0.0,
                f"{prefix}_seq_logprob_std": 0.0,
                f"{prefix}_valid_token_count": 0.0,
                f"{prefix}_valid_sequence_count": 0.0,
            }

        # Select before reducing instead of multiplying by zero: IEEE
        # ``nan * 0`` is still ``nan``, so a non-finite sentinel outside the
        # response mask must never contaminate a response-only statistic.
        valid_sequences = valid_mask.any(dim=-1)
        masked_log_probs = torch.where(valid_mask, log_probs, torch.zeros_like(log_probs))
        valid_lengths = valid_mask.sum(dim=-1)
        seq_mean = masked_log_probs.sum(dim=-1)[valid_sequences] / valid_lengths[valid_sequences]
        return {
            f"{prefix}_token_logprob_mean": valid_log_probs.mean().item(),
            f"{prefix}_token_logprob_std": valid_log_probs.std(unbiased=False).item(),
            f"{prefix}_seq_logprob_mean": seq_mean.mean().item(),
            f"{prefix}_seq_logprob_std": seq_mean.std(unbiased=False).item(),
            f"{prefix}_valid_token_count": float(valid_log_probs.numel()),
            f"{prefix}_valid_sequence_count": float(valid_sequences.sum().item()),
        }

    @staticmethod
    def _masked_mean_item(values: torch.Tensor, mask: torch.Tensor) -> float:
        denom = mask.sum()
        if denom.item() <= 0:
            return 0.0
        masked_values = torch.where(mask.bool(), values, torch.zeros_like(values))
        return ((masked_values * mask).sum() / denom).item()

    @staticmethod
    def _masked_max_item(values: torch.Tensor, mask: torch.Tensor) -> float:
        valid_mask = mask.bool()
        if not valid_mask.any():
            return 0.0
        return values.masked_fill(~valid_mask, float("-inf")).max().item()

    @staticmethod
    def _apply_advantage_shaping_response_cap(
        shaping_mask: torch.Tensor,
        max_response_tokens: int | None,
    ) -> torch.Tensor:
        """Apply an optional prefix cap strictly on the response axis."""

        if max_response_tokens is None:
            return shaping_mask
        max_response_tokens = int(max_response_tokens)
        if max_response_tokens <= 0:
            raise ValueError(
                "opsd.advantage_shaping.max_response_tokens must be positive when set"
            )
        response_positions = torch.arange(
            shaping_mask.size(-1), device=shaping_mask.device
        ).unsqueeze(0)
        return shaping_mask * (response_positions < max_response_tokens).to(shaping_mask.dtype)

    def _shape_student_advantages(
        self,
        *,
        advantages: torch.Tensor,
        student_log_probs: torch.Tensor,
        teacher_log_probs: torch.Tensor,
        response_mask: torch.Tensor,
        distill_mask: torch.Tensor,
        advantage_shaping_config: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Build detached teacher evidence and redistribute verifier advantage."""

        if advantage_shaping_config.get("score_source") != "teacher_minus_student_logprob":
            raise ValueError("Only teacher_minus_student_logprob advantage shaping is supported")
        teacher_evidence = (teacher_log_probs - student_log_probs).detach()
        shaping_mask = (
            distill_mask
            if bool(advantage_shaping_config.get("use_distill_mask", True))
            else response_mask
        )
        shaping_mask = self._apply_advantage_shaping_response_cap(
            shaping_mask,
            advantage_shaping_config.get("max_response_tokens"),
        )
        # Fail closed before arithmetic: a malformed PAD or prompt-derived mask
        # must never be tolerated merely because PPO later applies its own mask.
        if torch.any(shaping_mask.bool() & ~response_mask.bool()):
            raise RuntimeError("Advantage shaping selected a non-response or padded token")
        shaped_advantages, metrics = shape_advantages_with_centered_teacher_evidence(
            advantages=advantages,
            teacher_evidence_scores=teacher_evidence,
            response_mask=response_mask,
            shaping_mask=shaping_mask,
            scale=float(advantage_shaping_config.get("scale", 1.0)),
            normalize=advantage_shaping_config.get("normalize"),
            clip_z=advantage_shaping_config.get("clip_z"),
            allow_token_sign_flip=bool(
                advantage_shaping_config.get("allow_token_sign_flip", False)
            ),
            max_delta_fraction=advantage_shaping_config.get("max_delta_fraction"),
        )
        return shaped_advantages, teacher_evidence, shaping_mask, {
            key.replace("opsd/", "actor/"): value for key, value in metrics.items()
        }

    @staticmethod
    def _build_response_only_steering_mask(
        attention_mask: torch.Tensor,
        response_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Place the actual-response mask on the full sequence axis.

        Actor/teacher inputs end with the fixed-width response tensor. Prompt
        and left-padding positions are therefore the prefix before that
        response span. This helper fails closed if the supplied response mask
        is not a subset of the full attention mask.
        """

        if attention_mask.ndim != 2 or response_attention_mask.ndim != 2:
            raise ValueError("steering attention masks must both be rank-2")
        if attention_mask.size(0) != response_attention_mask.size(0):
            raise ValueError(
                "steering attention-mask batch mismatch: "
                f"{tuple(attention_mask.shape)} vs {tuple(response_attention_mask.shape)}"
            )
        response_width = response_attention_mask.size(-1)
        if response_width > attention_mask.size(-1):
            raise ValueError(
                "steering response width exceeds the full input width: "
                f"{response_width} > {attention_mask.size(-1)}"
            )
        full_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        full_mask[:, -response_width:] = response_attention_mask.bool()
        if torch.any(full_mask & ~attention_mask.bool()):
            raise RuntimeError(
                "response-only steering mask selected a prompt/PAD position outside attention"
            )
        return full_mask

    def _teacher_model_name(self, opsd_config: dict | None = None) -> str:
        teacher_model = self.config.get("opsd_teacher_model", "actor")
        if opsd_config is not None:
            teacher_model = opsd_config.get("teacher_model", teacher_model)
        return teacher_model

    def _use_ema_teacher(self, opsd_config: dict | None = None) -> bool:
        return self.teacher_actor_module is not None and self._teacher_model_name(opsd_config) == "ema"

    def _use_separate_teacher(self, opsd_config: dict | None = None) -> bool:
        return self.teacher_actor_module is not None and self._teacher_model_name(opsd_config) == "separate"

    def _use_independent_teacher(self, opsd_config: dict | None = None) -> bool:
        return self.teacher_actor_module is not None and self._teacher_model_name(opsd_config) in {
            "ema",
            "fixed",
            "separate",
        }

    @staticmethod
    def _named_tensor_map(module, *, include_buffers: bool = False) -> dict[str, torch.Tensor]:
        items = module.named_buffers() if include_buffers else module.named_parameters()
        return {name: tensor for name, tensor in items}

    @staticmethod
    def _update_tensor_like_(target: torch.Tensor, source: torch.Tensor, *, ema_rate: float | None) -> None:
        if hasattr(target, "_local_tensor") and hasattr(source, "_local_tensor"):
            target_tensor = target._local_tensor
            source_tensor = source._local_tensor.to(target_tensor.device, non_blocking=True)
        else:
            target_tensor = target.data if isinstance(target, torch.nn.Parameter) else target
            source_tensor = (source.data if isinstance(source, torch.nn.Parameter) else source).to(
                target_tensor.device, non_blocking=True
            )

        if ema_rate is None:
            target_tensor.copy_(source_tensor)
        else:
            target_tensor.mul_(1.0 - ema_rate).add_(source_tensor, alpha=ema_rate)

    def _sync_or_update_teacher_module(self, *, ema_rate: float | None) -> None:
        """Initialize/update an EMA teacher from the actor.

        Fixed and separately trainable teachers are loaded from their own model
        path and must never pass through this function: doing so would silently
        overwrite the very independence requested by their configuration.
        """

        if self.teacher_actor_module is None:
            return

        with torch.no_grad():
            actor_params = self._named_tensor_map(self.actor_module)
            teacher_params = self._named_tensor_map(self.teacher_actor_module)
            if actor_params.keys() != teacher_params.keys():
                raise RuntimeError("Actor and EMA teacher parameter sets do not match.")
            for name, teacher_param in teacher_params.items():
                self._update_tensor_like_(teacher_param, actor_params[name], ema_rate=ema_rate)

            actor_buffers = self._named_tensor_map(self.actor_module, include_buffers=True)
            teacher_buffers = self._named_tensor_map(self.teacher_actor_module, include_buffers=True)
            if actor_buffers.keys() != teacher_buffers.keys():
                raise RuntimeError("Actor and EMA teacher buffer sets do not match.")
            for name, teacher_buffer in teacher_buffers.items():
                self._update_tensor_like_(teacher_buffer, actor_buffers[name], ema_rate=None)

        self._teacher_initialized = True

    def _ensure_teacher_initialized(self, opsd_config: dict | None = None) -> None:
        if self._use_ema_teacher(opsd_config) and not self._teacher_initialized:
            self._sync_or_update_teacher_module(ema_rate=None)

    def mark_teacher_initialized(self) -> None:
        self._teacher_initialized = True

    def _get_distill_teacher_module(self, opsd_config: dict | None = None) -> torch.nn.Module:
        self._ensure_teacher_initialized(opsd_config)
        if self._use_independent_teacher(opsd_config):
            return self.teacher_actor_module
        return self.actor_module

    def _optimizer_step(self):
        grad_norm = super()._optimizer_step()
        if self._use_ema_teacher() and getattr(self, "_last_optimizer_step_succeeded", True):
            self._sync_or_update_teacher_module(ema_rate=float(self.config.get("opsd_teacher_ema_rate", 0.05)))
        return grad_norm

    def _teacher_optimizer_step(self) -> tuple[torch.Tensor, bool]:
        if self.teacher_optimizer is None or self.teacher_actor_module is None:
            raise RuntimeError("A separately trainable OPSD teacher requires its own model and optimizer.")
        if self.scaler is not None:
            raise NotImplementedError("Separate OPSD teacher optimization currently requires bf16/fp32, not fp16.")

        if isinstance(self.teacher_actor_module, FSDP):
            grad_norm = self.teacher_actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.teacher_actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(
                self.teacher_actor_module.parameters(), max_norm=self.config.grad_clip
            )
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.teacher_actor_module.parameters(), max_norm=self.config.grad_clip
            )

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()
        if not torch.isfinite(grad_norm):
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            print(f"WARN: rank {rank} OPSD teacher grad_norm is not finite: {grad_norm}")
            self.teacher_optimizer.zero_grad()
            did_step = False
        else:
            self.teacher_optimizer.step()
            did_step = True
        return grad_norm, did_step

    def _backward_loss(self, loss: torch.Tensor) -> None:
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    @staticmethod
    def _make_steering_capture_hook(captured: dict[int, torch.Tensor], layer_idx: int):
        def hook(_module, _inputs, output):
            captured[layer_idx] = output[0] if isinstance(output, tuple) else output

        return hook

    def _make_policy_gradient_probe_hook(
        self,
        probes: dict[int, dict[str, torch.Tensor]],
        layer_idx: int,
        *,
        steering_apply_mask: torch.Tensor,
        steering_attention_mask: torch.Tensor,
        crossfit_fold: torch.Tensor | None,
    ):
        """Inject differentiable zero probes on the exact steering positions.

        The gradient with respect to the shared ``full`` probe is the sum of
        gradients with respect to all response-position activations.  Optional
        fold probes are zero too, but receive only the gradient from rows in
        their own prompt fold.  The actual vectors are detached after the
        distributed reduction, so this construction never creates a
        second-order actor update.
        """

        def hook(module, inputs, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            hidden_width = int(hidden_states.size(-1))
            if layer_idx in probes:
                raise RuntimeError(
                    f"policy-gradient probe hook fired twice for layer {layer_idx}"
                )
            full_probe = torch.zeros(
                1,
                hidden_width,
                dtype=torch.float32,
                device=hidden_states.device,
                requires_grad=True,
            )
            layer_probes: dict[str, torch.Tensor] = {"full": full_probe}
            row_vectors: torch.Tensor = full_probe
            if crossfit_fold is not None:
                folds = crossfit_fold.reshape(-1).to(
                    device=hidden_states.device, dtype=torch.long
                )
                if torch.any((folds != 0) & (folds != 1)):
                    raise RuntimeError(
                        "policy-gradient cross-fit folds must be exactly 0 or 1"
                    )
                fold_probes = torch.zeros(
                    2,
                    hidden_width,
                    dtype=torch.float32,
                    device=hidden_states.device,
                    requires_grad=True,
                )
                layer_probes["fold"] = fold_probes
                row_vectors = full_probe.expand(folds.numel(), -1) + fold_probes.index_select(
                    0, folds
                )
            probes[layer_idx] = layer_probes
            apply_zero_probe = self._make_steering_apply_hook(
                row_vectors,
                1.0,
                steering_apply_mask,
                steering_attention_mask,
            )
            return apply_zero_probe(module, inputs, output)

        return hook

    @staticmethod
    def _sum_response_activations_fp32(
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum only valid response activations using FP32 accumulation.

        Supports the ordinary padded ``[batch, seq, hidden]`` layout and
        VERL's remove-padding ``[1, total_nonpad, hidden]`` layout. Prompt and
        PAD positions never enter either reduction.
        """

        batch_size = attention_mask.size(0)
        response_length = response_mask.size(-1)
        token_counts = response_mask.to(dtype=torch.float32).sum(dim=-1, keepdim=True)

        if hidden_states.dim() != 3:
            raise RuntimeError(
                f"Steering capture expects rank-3 hidden states, got {tuple(hidden_states.shape)}"
            )
        if hidden_states.size(0) == batch_size and hidden_states.size(1) == attention_mask.size(1):
            response_hidden = hidden_states[:, -response_length:, :].to(torch.float32)
            response_weight = response_mask.to(device=response_hidden.device, dtype=torch.float32)
            return (response_hidden * response_weight.unsqueeze(-1)).sum(dim=1), token_counts.to(
                response_hidden.device
            )

        expected_nonpad = int(attention_mask.sum().item())
        if hidden_states.size(0) != 1 or hidden_states.size(1) != expected_nonpad:
            raise RuntimeError(
                "Unsupported packed steering capture shape: "
                f"hidden={tuple(hidden_states.shape)} attention={tuple(attention_mask.shape)} "
                f"expected_nonpad={expected_nonpad}"
            )

        packed = hidden_states.squeeze(0)
        source_sums = torch.zeros(
            batch_size,
            packed.size(-1),
            dtype=torch.float32,
            device=packed.device,
        )
        cursor = 0
        for sample_idx in range(batch_size):
            sample_nonpad = int(attention_mask[sample_idx].sum().item())
            sample_response = int(response_mask[sample_idx].sum().item())
            if sample_response > sample_nonpad:
                raise RuntimeError(
                    f"Response mask exceeds attended tokens for steering source {sample_idx}: "
                    f"response={sample_response} nonpad={sample_nonpad}"
                )
            sample_end = cursor + sample_nonpad
            if sample_response:
                source_sums[sample_idx] = packed[
                    sample_end - sample_response : sample_end
                ].to(torch.float32).sum(dim=0)
            cursor = sample_end
        if cursor != packed.size(0):
            raise RuntimeError(f"Packed steering cursor mismatch: {cursor} != {packed.size(0)}")
        return source_sums, token_counts.to(source_sums.device)

    def _extract_sdpo_steering_vectors(
        self,
        micro_batch: dict[str, torch.Tensor],
        *,
        opsd_config: dict,
        module: torch.nn.Module,
        use_remove_padding: bool,
    ) -> tuple[dict[int, torch.Tensor] | None, dict[str, float], dict[str, Any]]:
        if "steering_source_input_ids" not in micro_batch:
            return None, {}, {}

        steering_config = opsd_config.get("steering", {}) or {}
        source_mode = steering_config.get("source_mode", "caa")
        activation_aggregation = steering_config.get("activation_aggregation", "per_rollout")
        if activation_aggregation not in {"per_rollout", "pooled_tokens"}:
            raise ValueError(
                "Invalid opsd.steering.activation_aggregation: "
                f"{activation_aggregation}. Must be per_rollout or pooled_tokens"
            )
        if not bool(steering_config.get("detach_vectors", True)):
            raise ValueError("Steering vectors must remain detached")
        layer_modules = resolve_fractional_layer_modules(
            module,
            steering_config.get("layer_fractions", ""),
            expected_total_layers=steering_config.get("expected_total_layers"),
            expected_layer_indices=steering_config.get("expected_layer_indices"),
        )

        source_input_ids = micro_batch["steering_source_input_ids"]
        source_attention_mask = micro_batch["steering_source_attention_mask"]
        source_position_ids = micro_batch["steering_source_position_ids"]
        source_response_mask = micro_batch["steering_source_response_mask"]
        candidate_mask = micro_batch["steering_source_candidate_mask"].bool()
        source_signs = micro_batch["steering_source_signs"]
        batch_size, max_candidates = source_input_ids.shape[:2]
        active_indices = candidate_mask.reshape(-1).nonzero(as_tuple=False).flatten()
        has_active_candidates = active_indices.numel() > 0
        forward_indices = active_indices
        if not has_active_candidates:
            # Every FSDP rank must enter the same source-forward collectives.
            forward_indices = torch.zeros(1, device=candidate_mask.device, dtype=torch.long)

        def flatten_and_select(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(batch_size * max_candidates, *tensor.shape[2:]).index_select(
                0, forward_indices
            )

        input_ids = flatten_and_select(source_input_ids)
        attention_mask = flatten_and_select(source_attention_mask)
        position_ids = flatten_and_select(source_position_ids)
        response_mask = flatten_and_select(source_response_mask)
        active_source_signs = source_signs.reshape(-1).index_select(0, forward_indices)

        captured: dict[int, torch.Tensor] = {}
        handles = [
            layer.register_forward_hook(self._make_steering_capture_hook(captured, layer_idx))
            for layer_idx, layer in layer_modules.items()
        ]
        try:
            with torch.no_grad():
                super()._forward_micro_batch(
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "position_ids": position_ids,
                        "responses": input_ids[:, -response_mask.size(-1) :],
                        "response_mask": response_mask,
                        "pad_token_id": micro_batch.get("pad_token_id", 0),
                    },
                    temperature=1.0,
                    calculate_entropy=False,
                    actor_module=module,
                    use_remove_padding=use_remove_padding,
                )
        finally:
            for handle in handles:
                handle.remove()

        positive_mask = source_signs > 0
        negative_mask = source_signs < 0
        metrics = {
            "actor/opsd_steering_layer_count": float(len(layer_modules)),
            "actor/opsd_steering_candidate_mean": candidate_mask.float().sum(dim=-1).mean().item(),
            "actor/opsd_steering_positive_mean": positive_mask.float().sum(dim=-1).mean().item(),
            "actor/opsd_steering_negative_mean": negative_mask.float().sum(dim=-1).mean().item(),
            "actor/opsd_steering_active_rate": candidate_mask.any(dim=-1).float().mean().item(),
            # DataProto concatenates per-rank metric dictionaries before
            # reduction and therefore requires an identical key set on every
            # rank. A rank whose local prompt group is not mixed still enters
            # the graph-connected dummy source forward, but has no mathematical
            # steering vector; represent that empty local statistic as zero.
            # This is also consistent with the active path, where invalid
            # per-target vectors are explicitly zeroed before norms are taken.
            "actor/opsd_steering_vector_norm_mean": 0.0,
            "actor/opsd_steering_vector_norm_max": 0.0,
            "actor/opsd_steering_raw_vector_norm_mean": 0.0,
            "actor/opsd_steering_raw_vector_norm_max": 0.0,
            "actor/opsd_steering_applied_vector_norm_mean": 0.0,
            "actor/opsd_steering_applied_vector_norm_max": 0.0,
            "actor/opsd_steering_zero_vector_rate": 0.0,
            "actor/opsd_steering_per_rollout_normalization": float(
                activation_aggregation == "per_rollout"
            ),
            "actor/opsd_steering_fp32_accumulation": 1.0,
        }
        audit_details: dict[str, Any] = {
            "activation_aggregation": activation_aggregation,
            "accumulation_dtype": "float32",
            "source_mode": source_mode,
            "selected_layers": sorted(layer_modules),
            "candidate_mask": candidate_mask,
            "source_signs": source_signs,
            "source_response_token_counts": source_response_mask.sum(dim=-1),
        }
        if not has_active_candidates:
            return None, metrics, audit_details

        target_indices = (
            torch.arange(batch_size, device=source_input_ids.device)
            .unsqueeze(1)
            .expand(batch_size, max_candidates)
            .reshape(-1)
            .index_select(0, active_indices)
        )
        steering_vectors: dict[int, torch.Tensor] = {}
        vector_norms: dict[int, torch.Tensor] = {}
        raw_vector_norms: dict[int, torch.Tensor] = {}
        applied_vector_norms: dict[int, torch.Tensor] = {}
        for layer_idx, hidden_states in captured.items():
            source_sums, source_token_counts = self._sum_response_activations_fp32(
                hidden_states,
                attention_mask=attention_mask,
                response_mask=response_mask,
            )
            if source_sums.dtype != torch.float32 or source_token_counts.dtype != torch.float32:
                raise RuntimeError("Steering activation accumulation must remain FP32")
            if activation_aggregation == "per_rollout":
                source_values = source_sums / source_token_counts.clamp_min(1.0)
                source_weights = (source_token_counts > 0).to(torch.float32)
            else:
                source_values = source_sums
                source_weights = source_token_counts

            target_indices_device = target_indices.to(source_values.device)
            signs = active_source_signs.to(source_values.device)
            positive_active = signs > 0
            negative_active = signs < 0
            positive_sums = torch.zeros(
                batch_size, source_values.size(-1), dtype=torch.float32, device=source_values.device
            )
            negative_sums = torch.zeros_like(positive_sums)
            positive_weights = torch.zeros(
                batch_size, 1, dtype=torch.float32, device=source_values.device
            )
            negative_weights = torch.zeros_like(positive_weights)
            if positive_active.any():
                positive_sums.index_add_(
                    0, target_indices_device[positive_active], source_values[positive_active]
                )
                positive_weights.index_add_(
                    0, target_indices_device[positive_active], source_weights[positive_active]
                )
            if negative_active.any():
                negative_sums.index_add_(
                    0, target_indices_device[negative_active], source_values[negative_active]
                )
                negative_weights.index_add_(
                    0, target_indices_device[negative_active], source_weights[negative_active]
                )

            positive_mean = positive_sums / positive_weights.clamp_min(1.0)
            negative_mean = negative_sums / negative_weights.clamp_min(1.0)
            if source_mode == "caa":
                vectors = positive_mean - negative_mean
                valid_vectors = (positive_weights > 0) & (negative_weights > 0)
            elif source_mode == "positive":
                vectors = positive_mean
                valid_vectors = positive_weights > 0
            else:
                raise ValueError(f"Unsupported opsd.steering.source_mode: {source_mode}")
            vectors = vectors * valid_vectors.to(torch.float32)
            raw_vector_norms[layer_idx] = vectors.norm(dim=-1).detach()
            vectors = self._normalize_steering_vectors(vectors, steering_config.get("normalize"))
            if vectors.dtype != torch.float32:
                raise RuntimeError("Completed steering vectors must remain FP32 until application")
            steering_vectors[layer_idx] = vectors.detach()
            vector_norms[layer_idx] = vectors.norm(dim=-1).detach()
            applied_vector_norms[layer_idx] = (
                vector_norms[layer_idx] * abs(float(steering_config.get("scale", 1.0)))
            )

        all_norms = torch.stack(list(vector_norms.values()), dim=0)
        all_raw_norms = torch.stack(list(raw_vector_norms.values()), dim=0)
        all_applied_norms = torch.stack(list(applied_vector_norms.values()), dim=0)
        metrics["actor/opsd_steering_raw_vector_norm_mean"] = all_raw_norms.mean().item()
        metrics["actor/opsd_steering_raw_vector_norm_max"] = all_raw_norms.max().item()
        metrics["actor/opsd_steering_vector_norm_mean"] = all_norms.mean().item()
        metrics["actor/opsd_steering_vector_norm_max"] = all_norms.max().item()
        metrics["actor/opsd_steering_applied_vector_norm_mean"] = all_applied_norms.mean().item()
        metrics["actor/opsd_steering_applied_vector_norm_max"] = all_applied_norms.max().item()
        metrics["actor/opsd_steering_zero_vector_rate"] = (
            (all_raw_norms <= 1e-6).float().mean().item()
        )
        audit_details["raw_vector_norms"] = raw_vector_norms
        audit_details["vector_norms"] = vector_norms
        audit_details["applied_vector_norms"] = applied_vector_norms
        audit_details["vector_dtype"] = "float32"
        return steering_vectors, metrics, audit_details

    def _extract_global_batch_sdpo_steering_vectors(
        self,
        source_micro_batches: list[DataProto],
        *,
        opsd_config: dict,
        module: torch.nn.Module,
        use_remove_padding: bool,
        dp_group=None,
        pad_token_id: int = 0,
    ) -> tuple[
        dict[int, torch.Tensor] | None,
        dict[str, float],
        dict[str, Any],
        dict[str, Any] | None,
    ]:
        """Construct one CAA vector from the complete distributed optimizer batch.

        Every rank forwards each rollout in its local optimizer shard exactly
        once.  Only FP32 positive/negative activation sums and denominators are
        communicated, so the global path never creates a
        targets-by-global-sources sequence tensor.
        """

        steering_config = opsd_config.get("steering", {}) or {}
        if steering_config.get("source_mode", "caa") != "caa":
            raise ValueError("global_batch steering requires source_mode=caa")
        if steering_config.get("caa_scope", "same_prompt") != "global_batch":
            raise ValueError("global batch vector extraction requires caa_scope=global_batch")
        if not bool(steering_config.get("detach_vectors", True)):
            raise ValueError("Steering vectors must remain detached")
        activation_aggregation = steering_config.get("activation_aggregation", "per_rollout")
        if activation_aggregation not in {"per_rollout", "pooled_tokens"}:
            raise ValueError(
                "Invalid opsd.steering.activation_aggregation: "
                f"{activation_aggregation}"
            )
        if not source_micro_batches:
            raise ValueError("global_batch steering requires at least one local source microbatch")
        gap_config = steering_config.get("gap_diagnostics", {}) or {}
        gap_active = bool(gap_config.get("enabled", False))
        crossfit_enabled = gap_active and bool(gap_config.get("crossfit_enabled", True))

        layer_modules = resolve_fractional_layer_modules(
            module,
            steering_config.get("layer_fractions", ""),
            expected_total_layers=steering_config.get("expected_total_layers"),
            expected_layer_indices=steering_config.get("expected_layer_indices"),
        )
        device = get_device_id()
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        if distributed:
            local_micro_count = torch.tensor(
                [len(source_micro_batches), len(source_micro_batches)],
                dtype=torch.int64,
                device=device,
            )
            torch.distributed.all_reduce(
                local_micro_count[:1], op=torch.distributed.ReduceOp.MIN, group=dp_group
            )
            torch.distributed.all_reduce(
                local_micro_count[1:], op=torch.distributed.ReduceOp.MAX, group=dp_group
            )
            if local_micro_count[0] != local_micro_count[1]:
                raise RuntimeError(
                    "global_batch steering requires the same source microbatch count on every DP rank: "
                    f"min={int(local_micro_count[0])} max={int(local_micro_count[1])}"
                )

        local_class_sums: dict[int, torch.Tensor] = {}
        local_class_weights: dict[int, torch.Tensor] = {}
        local_fold_class_sums: dict[int, torch.Tensor] = {}
        local_fold_class_weights: dict[int, torch.Tensor] = {}
        local_rollout_counts = torch.zeros(2, dtype=torch.float32, device=device)
        local_response_token_counts = torch.zeros(2, dtype=torch.float32, device=device)
        local_fold_rollout_counts = torch.zeros(2, 2, dtype=torch.float32, device=device)

        for source_micro_batch in source_micro_batches:
            source_micro_batch = source_micro_batch.to(device)
            model_inputs = {**source_micro_batch.batch, "pad_token_id": pad_token_id}
            outcome_sign = model_inputs["steering_source_outcome_sign"].reshape(-1)
            if outcome_sign.numel() != model_inputs["input_ids"].size(0):
                raise RuntimeError(
                    "global_batch steering outcome signs must have one entry per source rollout"
                )
            if torch.any((outcome_sign != 1) & (outcome_sign != -1)):
                raise RuntimeError("global_batch steering outcome signs must be exactly +1 or -1")
            crossfit_fold = None
            if crossfit_enabled:
                if "opsd_gap_crossfit_fold" not in model_inputs:
                    raise KeyError("cross-fit gap diagnostics require opsd_gap_crossfit_fold")
                crossfit_fold = model_inputs["opsd_gap_crossfit_fold"].reshape(-1)
                if crossfit_fold.numel() != outcome_sign.numel():
                    raise RuntimeError("cross-fit fold must have one entry per source rollout")
                if torch.any((crossfit_fold != 0) & (crossfit_fold != 1)):
                    raise RuntimeError("cross-fit fold values must be exactly 0 or 1")

            captured: dict[int, torch.Tensor] = {}
            handles = [
                layer.register_forward_hook(self._make_steering_capture_hook(captured, layer_idx))
                for layer_idx, layer in layer_modules.items()
            ]
            try:
                with torch.no_grad():
                    super()._forward_micro_batch(
                        {
                            "input_ids": model_inputs["input_ids"],
                            "attention_mask": model_inputs["attention_mask"],
                            "position_ids": model_inputs["position_ids"],
                            "responses": model_inputs["responses"],
                            "response_mask": model_inputs["response_mask"],
                            "pad_token_id": pad_token_id,
                        },
                        temperature=1.0,
                        calculate_entropy=False,
                        actor_module=module,
                        use_remove_padding=use_remove_padding,
                    )
            finally:
                for handle in handles:
                    handle.remove()

            positive = outcome_sign > 0
            negative = outcome_sign < 0
            response_counts = model_inputs["response_mask"].to(torch.float32).sum(dim=-1)
            if torch.any(response_counts <= 0):
                raise RuntimeError("global_batch CAA sources must contain response tokens")
            local_rollout_counts[0] += positive.sum()
            local_rollout_counts[1] += negative.sum()
            local_response_token_counts[0] += response_counts[positive].sum()
            local_response_token_counts[1] += response_counts[negative].sum()
            if crossfit_fold is not None:
                for fold in (0, 1):
                    in_fold = crossfit_fold == fold
                    local_fold_rollout_counts[fold, 0] += (in_fold & positive).sum()
                    local_fold_rollout_counts[fold, 1] += (in_fold & negative).sum()

            for layer_idx, hidden_states in captured.items():
                source_sums, source_token_counts = self._sum_response_activations_fp32(
                    hidden_states,
                    attention_mask=model_inputs["attention_mask"],
                    response_mask=model_inputs["response_mask"],
                )
                if source_sums.dtype != torch.float32 or source_token_counts.dtype != torch.float32:
                    raise RuntimeError("Global CAA activation accumulation must remain FP32")
                if activation_aggregation == "per_rollout":
                    source_values = source_sums / source_token_counts.clamp_min(1.0)
                    source_weights = torch.ones_like(source_token_counts)
                else:
                    source_values = source_sums
                    source_weights = source_token_counts
                if layer_idx not in local_class_sums:
                    local_class_sums[layer_idx] = torch.zeros(
                        2, source_values.size(-1), dtype=torch.float32, device=source_values.device
                    )
                    local_class_weights[layer_idx] = torch.zeros(
                        2, 1, dtype=torch.float32, device=source_values.device
                    )
                    if crossfit_enabled:
                        local_fold_class_sums[layer_idx] = torch.zeros(
                            2,
                            2,
                            source_values.size(-1),
                            dtype=torch.float32,
                            device=source_values.device,
                        )
                        local_fold_class_weights[layer_idx] = torch.zeros(
                            2,
                            2,
                            1,
                            dtype=torch.float32,
                            device=source_values.device,
                        )
                if positive.any():
                    local_class_sums[layer_idx][0] += source_values[positive].sum(dim=0)
                    local_class_weights[layer_idx][0] += source_weights[positive].sum()
                if negative.any():
                    local_class_sums[layer_idx][1] += source_values[negative].sum(dim=0)
                    local_class_weights[layer_idx][1] += source_weights[negative].sum()
                if crossfit_fold is not None:
                    for fold in (0, 1):
                        for class_index, class_mask in ((0, positive), (1, negative)):
                            selected = (crossfit_fold == fold) & class_mask
                            if selected.any():
                                local_fold_class_sums[layer_idx][fold, class_index] += (
                                    source_values[selected].sum(dim=0)
                                )
                                local_fold_class_weights[layer_idx][fold, class_index] += (
                                    source_weights[selected].sum()
                                )

        # all_reduce below mutates its inputs, so retain rank-local sufficient
        # statistics for an independent distributed audit.
        audit_local_class_sums = {
            layer_idx: values.detach().clone() for layer_idx, values in local_class_sums.items()
        }
        audit_local_class_weights = {
            layer_idx: values.detach().clone() for layer_idx, values in local_class_weights.items()
        }
        global_rollout_counts = local_rollout_counts.clone()
        global_response_token_counts = local_response_token_counts.clone()
        global_fold_rollout_counts = local_fold_rollout_counts.clone()
        if distributed:
            torch.distributed.all_reduce(global_rollout_counts, group=dp_group)
            torch.distributed.all_reduce(global_response_token_counts, group=dp_group)
            if crossfit_enabled:
                torch.distributed.all_reduce(global_fold_rollout_counts, group=dp_group)
            for layer_idx in local_class_sums:
                torch.distributed.all_reduce(local_class_sums[layer_idx], group=dp_group)
                torch.distributed.all_reduce(local_class_weights[layer_idx], group=dp_group)
                if crossfit_enabled:
                    torch.distributed.all_reduce(
                        local_fold_class_sums[layer_idx], group=dp_group
                    )
                    torch.distributed.all_reduce(
                        local_fold_class_weights[layer_idx], group=dp_group
                    )

        globally_mixed = bool((global_rollout_counts > 0).all().item())
        steering_vectors: dict[int, torch.Tensor] = {}
        raw_norms = []
        vector_norms = []
        cross_rank_errors = []
        crossfit_vectors: dict[int, torch.Tensor] = {}
        crossfit_raw_norms = []
        crossfit_vector_norms = []
        crossfit_available = torch.zeros(2, dtype=torch.bool, device=device)
        if crossfit_enabled:
            crossfit_available[0] = bool((global_fold_rollout_counts[1] > 0).all())
            crossfit_available[1] = bool((global_fold_rollout_counts[0] > 0).all())
        global_class_sums: dict[int, torch.Tensor] = {}
        global_class_weights: dict[int, torch.Tensor] = {}
        for layer_idx in sorted(local_class_sums):
            class_sums = local_class_sums[layer_idx]
            class_weights = local_class_weights[layer_idx]
            global_class_sums[layer_idx] = class_sums.detach().clone()
            global_class_weights[layer_idx] = class_weights.detach().clone()
            raw = class_sums[0] / class_weights[0].clamp_min(1.0) - class_sums[1] / class_weights[
                1
            ].clamp_min(1.0)
            if not globally_mixed:
                raw = torch.zeros_like(raw)
            raw = raw.unsqueeze(0)
            vectors = self._normalize_steering_vectors(
                raw, steering_config.get("normalize")
            ).to(torch.float32)
            if distributed:
                vector_min = vectors.clone()
                vector_max = vectors.clone()
                torch.distributed.all_reduce(
                    vector_min, op=torch.distributed.ReduceOp.MIN, group=dp_group
                )
                torch.distributed.all_reduce(
                    vector_max, op=torch.distributed.ReduceOp.MAX, group=dp_group
                )
                cross_rank_errors.append((vector_max - vector_min).abs().max())
            else:
                cross_rank_errors.append(torch.zeros((), device=vectors.device))
            steering_vectors[layer_idx] = vectors.detach()
            raw_norms.append(raw.norm(dim=-1))
            vector_norms.append(vectors.norm(dim=-1))
            if crossfit_enabled:
                fold_vectors = []
                fold_raw_norms = []
                for target_fold, source_fold in ((0, 1), (1, 0)):
                    fold_class_sums = local_fold_class_sums[layer_idx][source_fold]
                    fold_class_weights = local_fold_class_weights[layer_idx][source_fold]
                    fold_raw = (
                        fold_class_sums[0] / fold_class_weights[0].clamp_min(1.0)
                        - fold_class_sums[1] / fold_class_weights[1].clamp_min(1.0)
                    )
                    if not bool(crossfit_available[target_fold].item()):
                        fold_raw = torch.zeros_like(fold_raw)
                    fold_raw_norms.append(fold_raw.norm().reshape(1))
                    fold_vectors.append(
                        self._normalize_steering_vectors(
                            fold_raw.unsqueeze(0), steering_config.get("normalize")
                        ).squeeze(0)
                    )
                crossfit_vectors[layer_idx] = torch.stack(fold_vectors).to(
                    torch.float32
                ).detach()
                crossfit_raw_norms.append(torch.cat(fold_raw_norms))
                crossfit_vector_norms.append(crossfit_vectors[layer_idx].norm(dim=-1))

        all_raw_norms = torch.cat(raw_norms) if raw_norms else torch.zeros(1, device=device)
        all_vector_norms = torch.cat(vector_norms) if vector_norms else torch.zeros(1, device=device)
        all_crossfit_raw_norms = (
            torch.cat(crossfit_raw_norms)
            if crossfit_raw_norms
            else torch.zeros(2, device=device)
        )
        all_crossfit_vector_norms = (
            torch.cat(crossfit_vector_norms)
            if crossfit_vector_norms
            else torch.zeros(2, device=device)
        )
        max_cross_rank_error = (
            torch.stack(cross_rank_errors).max().item() if cross_rank_errors else 0.0
        )
        steering_scale = abs(float(steering_config.get("scale", 1.0)))
        metrics = {
            "actor/opsd_steering_layer_count": float(len(layer_modules)),
            "actor/opsd_steering_candidate_mean": float(global_rollout_counts.sum().item()),
            "actor/opsd_steering_positive_mean": float(global_rollout_counts[0].item()),
            "actor/opsd_steering_negative_mean": float(global_rollout_counts[1].item()),
            "actor/opsd_steering_active_rate": float(globally_mixed),
            "actor/opsd_steering_vector_norm_mean": all_vector_norms.mean().item(),
            "actor/opsd_steering_vector_norm_max": all_vector_norms.max().item(),
            "actor/opsd_steering_raw_vector_norm_mean": all_raw_norms.mean().item(),
            "actor/opsd_steering_raw_vector_norm_max": all_raw_norms.max().item(),
            "actor/opsd_steering_applied_vector_norm_mean": (
                all_vector_norms * steering_scale
            ).mean().item(),
            "actor/opsd_steering_applied_vector_norm_max": (
                all_vector_norms * steering_scale
            ).max().item(),
            "actor/opsd_steering_zero_vector_rate": float((all_raw_norms <= 1e-6).float().mean().item()),
            "actor/opsd_steering_per_rollout_normalization": float(
                activation_aggregation == "per_rollout"
            ),
            "actor/opsd_steering_fp32_accumulation": 1.0,
            "actor/opsd_steering_global_batch_scope": 1.0,
            "actor/opsd_steering_global_positive_rollouts": float(global_rollout_counts[0].item()),
            "actor/opsd_steering_global_negative_rollouts": float(global_rollout_counts[1].item()),
            "actor/opsd_steering_global_positive_response_tokens": float(
                global_response_token_counts[0].item()
            ),
            "actor/opsd_steering_global_negative_response_tokens": float(
                global_response_token_counts[1].item()
            ),
            "actor/opsd_steering_global_vector_cross_rank_max_abs_error": max_cross_rank_error,
            "actor/opsd_gap_crossfit_enabled": float(crossfit_enabled),
            "actor/opsd_gap_crossfit_available_fold0": float(
                crossfit_available[0].item()
            ),
            "actor/opsd_gap_crossfit_available_fold1": float(
                crossfit_available[1].item()
            ),
        }
        audit_details: dict[str, Any] = {
            "caa_scope": "global_batch",
            "activation_aggregation": activation_aggregation,
            "accumulation_dtype": "float32",
            "source_mode": "caa",
            "selected_layers": sorted(layer_modules),
            "local_rollout_counts": local_rollout_counts.detach(),
            "global_rollout_counts": global_rollout_counts.detach(),
            "local_response_token_counts": local_response_token_counts.detach(),
            "global_response_token_counts": global_response_token_counts.detach(),
            "local_class_sums": audit_local_class_sums,
            "local_class_weights": audit_local_class_weights,
            "global_class_sums": global_class_sums,
            "global_class_weights": global_class_weights,
            "steering_vectors": {
                layer_idx: vector.detach().clone()
                for layer_idx, vector in steering_vectors.items()
            },
            "raw_vector_norms": {
                layer_idx: raw_norm.detach() for layer_idx, raw_norm in zip(sorted(layer_modules), raw_norms)
            },
            "vector_norms": {
                layer_idx: vector_norm.detach()
                for layer_idx, vector_norm in zip(sorted(layer_modules), vector_norms)
            },
            "applied_vector_norms": {
                layer_idx: (vector_norm * steering_scale).detach()
                for layer_idx, vector_norm in zip(sorted(layer_modules), vector_norms)
            },
            "vector_dtype": "float32",
            "cross_rank_max_abs_error": max_cross_rank_error,
            "crossfit_source_fold_for_target": torch.tensor(
                [1, 0], dtype=torch.int64, device=device
            ),
            "crossfit_global_fold_rollout_counts": global_fold_rollout_counts,
            "crossfit_available": crossfit_available,
            "crossfit_raw_vector_norms": all_crossfit_raw_norms,
            "crossfit_vector_norms": all_crossfit_vector_norms,
        }
        crossfit_state = None
        if crossfit_enabled:
            crossfit_state = {
                "vectors": crossfit_vectors,
                "available": crossfit_available,
                "source_fold_for_target": torch.tensor(
                    [1, 0], dtype=torch.int64, device=device
                ),
                "global_fold_rollout_counts": global_fold_rollout_counts,
                "raw_vector_norms": all_crossfit_raw_norms,
                "vector_norms": all_crossfit_vector_norms,
            }
        return (
            steering_vectors if globally_mixed else None,
            metrics,
            audit_details,
            crossfit_state,
        )

    def _extract_global_batch_policy_gradient_steering_vectors(
        self,
        source_micro_batches: list[DataProto],
        *,
        opsd_config: dict,
        module: torch.nn.Module,
        use_remove_padding: bool,
        dp_group=None,
        pad_token_id: int = 0,
    ) -> tuple[
        dict[int, torch.Tensor] | None,
        dict[str, float],
        dict[str, Any],
        dict[str, Any] | None,
    ]:
        """Construct a full-batch unit-L2 policy-gradient steering direction.

        Each microbatch performs a current-actor forward with differentiable
        *zero* additive probes at the selected response positions.  Gradients
        are requested only for those probes, accumulated in FP32, and
        all-reduced over the actor data-parallel group.  Model parameters are
        never gradient targets in this prepass.
        """

        steering_config = opsd_config.get("steering", {}) or {}
        if steering_config.get("source_mode") != "policy_gradient":
            raise ValueError(
                "policy-gradient vector extraction requires source_mode=policy_gradient"
            )
        if steering_config.get("caa_scope") != "global_batch":
            raise ValueError(
                "policy-gradient steering requires caa_scope=global_batch"
            )
        if steering_config.get("gradient_objective", "grpo_advantage") != "grpo_advantage":
            raise ValueError(
                "policy-gradient steering supports only gradient_objective=grpo_advantage"
            )
        if steering_config.get("gradient_aggregation", "per_rollout") != "per_rollout":
            raise ValueError(
                "policy-gradient steering supports only gradient_aggregation=per_rollout"
            )
        if not bool(steering_config.get("detach_vectors", True)):
            raise ValueError("Policy-gradient steering vectors must remain detached")
        if not source_micro_batches:
            raise ValueError(
                "policy-gradient steering requires at least one local source microbatch"
            )

        gap_config = steering_config.get("gap_diagnostics", {}) or {}
        crossfit_enabled = bool(gap_config.get("enabled", False)) and bool(
            gap_config.get("crossfit_enabled", True)
        )
        layer_modules = resolve_fractional_layer_modules(
            module,
            steering_config.get("layer_fractions", ""),
            expected_total_layers=steering_config.get("expected_total_layers"),
            expected_layer_indices=steering_config.get("expected_layer_indices"),
        )
        selected_layers = sorted(layer_modules)
        device = get_device_id()
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        if distributed:
            micro_count_range = torch.tensor(
                [len(source_micro_batches), len(source_micro_batches)],
                dtype=torch.int64,
                device=device,
            )
            torch.distributed.all_reduce(
                micro_count_range[:1], op=torch.distributed.ReduceOp.MIN, group=dp_group
            )
            torch.distributed.all_reduce(
                micro_count_range[1:], op=torch.distributed.ReduceOp.MAX, group=dp_group
            )
            if micro_count_range[0] != micro_count_range[1]:
                raise RuntimeError(
                    "policy-gradient steering requires the same source microbatch count "
                    "on every DP rank: "
                    f"min={int(micro_count_range[0])} max={int(micro_count_range[1])}"
                )

        local_gradient_sums: dict[int, torch.Tensor] = {}
        local_fold_gradient_sums: dict[int, torch.Tensor] = {}
        local_caa_class_sums: dict[int, torch.Tensor] = {}
        local_caa_class_weights: dict[int, torch.Tensor] = {}
        local_rollout_count = torch.zeros((), dtype=torch.float32, device=device)
        local_nonzero_advantage_count = torch.zeros(
            (), dtype=torch.float32, device=device
        )
        local_response_token_count = torch.zeros((), dtype=torch.float32, device=device)
        local_objective_sum = torch.zeros((), dtype=torch.float32, device=device)
        local_outcome_counts = torch.zeros(2, dtype=torch.float32, device=device)
        local_outcome_response_tokens = torch.zeros(
            2, dtype=torch.float32, device=device
        )
        local_fold_rollout_counts = torch.zeros(2, dtype=torch.float32, device=device)
        local_fold_nonzero_advantage_counts = torch.zeros(
            2, dtype=torch.float32, device=device
        )
        local_fold_outcome_counts = torch.zeros(
            2, 2, dtype=torch.float32, device=device
        )
        local_max_advantage_deviation = torch.zeros(
            (), dtype=torch.float32, device=device
        )

        for source_micro_batch in source_micro_batches:
            source_micro_batch = source_micro_batch.to(device)
            model_inputs = {**source_micro_batch.batch, "pad_token_id": pad_token_id}
            if "advantages" not in model_inputs:
                raise KeyError(
                    "policy-gradient steering requires the original GRPO advantages"
                )
            response_mask = model_inputs["response_mask"]
            response_attention_mask = model_inputs["response_attention_mask"]
            if torch.any(response_mask.bool() & ~response_attention_mask.bool()):
                raise RuntimeError(
                    "policy-gradient response_mask escaped response_attention_mask"
                )
            steering_apply_mask = self._build_response_only_steering_mask(
                model_inputs["attention_mask"], response_attention_mask
            )
            outcome_sign = model_inputs["steering_source_outcome_sign"].reshape(-1)
            if torch.any((outcome_sign != 1) & (outcome_sign != -1)):
                raise RuntimeError(
                    "policy-gradient outcome signs must be exactly +1 or -1"
                )
            crossfit_fold = None
            if crossfit_enabled:
                if "opsd_gap_crossfit_fold" not in model_inputs:
                    raise KeyError(
                        "policy-gradient cross-fit diagnostics require opsd_gap_crossfit_fold"
                    )
                crossfit_fold = model_inputs["opsd_gap_crossfit_fold"].reshape(-1)

            probes: dict[int, dict[str, torch.Tensor]] = {}
            captured: dict[int, torch.Tensor] = {}
            handles = [
                layer.register_forward_hook(
                    self._make_policy_gradient_probe_hook(
                        probes,
                        layer_idx,
                        steering_apply_mask=steering_apply_mask,
                        steering_attention_mask=model_inputs["attention_mask"],
                        crossfit_fold=crossfit_fold,
                    )
                )
                for layer_idx, layer in layer_modules.items()
            ]
            handles.extend(
                layer.register_forward_hook(
                    self._make_steering_capture_hook(captured, layer_idx)
                )
                for layer_idx, layer in layer_modules.items()
            )
            try:
                probe_outputs = self._forward_opsd_branch(
                    model_inputs,
                    temperature=1.0,
                    input_prefix="",
                    module=module,
                    track_grad=True,
                    use_remove_padding=use_remove_padding,
                )
            finally:
                for handle in handles:
                    handle.remove()
            if sorted(probes) != selected_layers:
                raise RuntimeError(
                    "policy-gradient probe hooks did not cover the configured layers: "
                    f"captured={sorted(probes)} expected={selected_layers}"
                )

            objective_sum, objective_details = (
                sequence_balanced_policy_gradient_objective(
                    log_probs=probe_outputs["log_probs"],
                    advantages=model_inputs["advantages"],
                    response_mask=response_mask,
                )
            )
            probe_refs: list[torch.Tensor] = []
            probe_keys: list[tuple[int, str]] = []
            for layer_idx in selected_layers:
                probe_refs.append(probes[layer_idx]["full"])
                probe_keys.append((layer_idx, "full"))
                if crossfit_enabled:
                    probe_refs.append(probes[layer_idx]["fold"])
                    probe_keys.append((layer_idx, "fold"))
            probe_grads = torch.autograd.grad(
                objective_sum,
                probe_refs,
                create_graph=False,
                retain_graph=False,
                allow_unused=False,
            )
            for (layer_idx, kind), gradient in zip(probe_keys, probe_grads):
                gradient = gradient.detach().to(dtype=torch.float32)
                if not torch.isfinite(gradient).all():
                    raise RuntimeError(
                        f"non-finite policy-gradient activation probe at layer {layer_idx}"
                    )
                if kind == "full":
                    if layer_idx not in local_gradient_sums:
                        local_gradient_sums[layer_idx] = torch.zeros_like(
                            gradient.squeeze(0), dtype=torch.float32
                        )
                    local_gradient_sums[layer_idx] += gradient.squeeze(0)
                else:
                    if layer_idx not in local_fold_gradient_sums:
                        local_fold_gradient_sums[layer_idx] = torch.zeros_like(
                            gradient, dtype=torch.float32
                        )
                    local_fold_gradient_sums[layer_idx] += gradient

            for layer_idx, hidden_states in captured.items():
                source_sums, source_token_counts = self._sum_response_activations_fp32(
                    hidden_states.detach(),
                    attention_mask=model_inputs["attention_mask"],
                    response_mask=response_mask,
                )
                source_values = source_sums / source_token_counts.clamp_min(1.0)
                source_weights = (source_token_counts > 0).to(torch.float32)
                if layer_idx not in local_caa_class_sums:
                    local_caa_class_sums[layer_idx] = torch.zeros(
                        2,
                        source_values.size(-1),
                        dtype=torch.float32,
                        device=source_values.device,
                    )
                    local_caa_class_weights[layer_idx] = torch.zeros(
                        2, 1, dtype=torch.float32, device=source_values.device
                    )
                for class_index, class_mask in (
                    (0, outcome_sign > 0),
                    (1, outcome_sign < 0),
                ):
                    if class_mask.any():
                        local_caa_class_sums[layer_idx][class_index] += source_values[
                            class_mask
                        ].sum(dim=0)
                        local_caa_class_weights[layer_idx][class_index] += source_weights[
                            class_mask
                        ].sum()

            sequence_advantages = objective_details["sequence_advantages"]
            response_lengths = objective_details["response_lengths"].to(
                device=device, dtype=torch.float32
            )
            local_rollout_count += float(objective_details["rollout_count"])
            local_nonzero_advantage_count += float(
                objective_details["nonzero_advantage_count"]
            )
            local_response_token_count += float(
                objective_details["response_token_count"]
            )
            local_objective_sum += objective_sum.detach().float()
            local_max_advantage_deviation = torch.maximum(
                local_max_advantage_deviation,
                torch.tensor(
                    objective_details["max_advantage_deviation"],
                    dtype=torch.float32,
                    device=device,
                ),
            )
            for class_index, class_mask in (
                (0, outcome_sign > 0),
                (1, outcome_sign < 0),
            ):
                local_outcome_counts[class_index] += class_mask.sum()
                local_outcome_response_tokens[class_index] += response_lengths[
                    class_mask
                ].sum()
            if crossfit_fold is not None:
                for fold in (0, 1):
                    in_fold = crossfit_fold == fold
                    local_fold_rollout_counts[fold] += in_fold.sum()
                    local_fold_nonzero_advantage_counts[fold] += (
                        in_fold & (sequence_advantages.abs() > 0)
                    ).sum()
                    for class_index, class_mask in (
                        (0, outcome_sign > 0),
                        (1, outcome_sign < 0),
                    ):
                        local_fold_outcome_counts[fold, class_index] += (
                            in_fold & class_mask
                        ).sum()

        materialized_parameter_grads = sum(
            parameter.grad is not None for parameter in module.parameters()
        )
        nonzero_parameter_grads = sum(
            parameter.grad is not None
            and bool(torch.any(parameter.grad.detach() != 0).item())
            for parameter in module.parameters()
        )
        if nonzero_parameter_grads:
            raise RuntimeError(
                "policy-gradient steering construction materialized nonzero model-parameter gradients"
            )

        audit_local_gradient_sums = {
            layer_idx: values.detach().clone()
            for layer_idx, values in local_gradient_sums.items()
        }
        audit_local_fold_gradient_sums = {
            layer_idx: values.detach().clone()
            for layer_idx, values in local_fold_gradient_sums.items()
        }
        audit_local_caa_class_sums = {
            layer_idx: values.detach().clone()
            for layer_idx, values in local_caa_class_sums.items()
        }
        audit_local_caa_class_weights = {
            layer_idx: values.detach().clone()
            for layer_idx, values in local_caa_class_weights.items()
        }
        global_gradient_sums = {
            layer_idx: values.detach().clone()
            for layer_idx, values in local_gradient_sums.items()
        }
        global_fold_gradient_sums = {
            layer_idx: values.detach().clone()
            for layer_idx, values in local_fold_gradient_sums.items()
        }
        global_caa_class_sums = {
            layer_idx: values.detach().clone()
            for layer_idx, values in local_caa_class_sums.items()
        }
        global_caa_class_weights = {
            layer_idx: values.detach().clone()
            for layer_idx, values in local_caa_class_weights.items()
        }
        global_rollout_count = local_rollout_count.clone()
        global_nonzero_advantage_count = local_nonzero_advantage_count.clone()
        global_response_token_count = local_response_token_count.clone()
        global_objective_sum = local_objective_sum.clone()
        global_outcome_counts = local_outcome_counts.clone()
        global_outcome_response_tokens = local_outcome_response_tokens.clone()
        global_fold_rollout_counts = local_fold_rollout_counts.clone()
        global_fold_nonzero_advantage_counts = (
            local_fold_nonzero_advantage_counts.clone()
        )
        global_fold_outcome_counts = local_fold_outcome_counts.clone()
        global_max_advantage_deviation = local_max_advantage_deviation.clone()
        if distributed:
            for tensor in (
                global_rollout_count,
                global_nonzero_advantage_count,
                global_response_token_count,
                global_objective_sum,
                global_outcome_counts,
                global_outcome_response_tokens,
                global_fold_rollout_counts,
                global_fold_nonzero_advantage_counts,
                global_fold_outcome_counts,
            ):
                torch.distributed.all_reduce(tensor, group=dp_group)
            torch.distributed.all_reduce(
                global_max_advantage_deviation,
                op=torch.distributed.ReduceOp.MAX,
                group=dp_group,
            )
            for layer_idx in selected_layers:
                torch.distributed.all_reduce(
                    global_gradient_sums[layer_idx], group=dp_group
                )
                if crossfit_enabled:
                    torch.distributed.all_reduce(
                        global_fold_gradient_sums[layer_idx], group=dp_group
                    )
                torch.distributed.all_reduce(
                    global_caa_class_sums[layer_idx], group=dp_group
                )
                torch.distributed.all_reduce(
                    global_caa_class_weights[layer_idx], group=dp_group
                )

        rollout_denominator = global_rollout_count.clamp_min(1.0)
        steering_vectors: dict[int, torch.Tensor] = {}
        raw_norms = []
        vector_norms = []
        cross_rank_errors = []
        source_fold_vectors: dict[int, torch.Tensor] = {}
        source_fold_raw_norms = []
        source_fold_vector_norms = []
        caa_reference_vectors: dict[int, torch.Tensor] = {}
        gradient_caa_cosines = []
        for layer_idx in selected_layers:
            raw = (
                global_gradient_sums[layer_idx] / rollout_denominator
            ).unsqueeze(0)
            vector = self._normalize_steering_vectors(
                raw, steering_config.get("normalize")
            ).to(torch.float32)
            steering_vectors[layer_idx] = vector.detach()
            raw_norms.append(raw.norm(dim=-1))
            vector_norms.append(vector.norm(dim=-1))
            if distributed:
                vector_min = vector.clone()
                vector_max = vector.clone()
                torch.distributed.all_reduce(
                    vector_min, op=torch.distributed.ReduceOp.MIN, group=dp_group
                )
                torch.distributed.all_reduce(
                    vector_max, op=torch.distributed.ReduceOp.MAX, group=dp_group
                )
                cross_rank_errors.append((vector_max - vector_min).abs().max())
            else:
                cross_rank_errors.append(torch.zeros((), device=vector.device))
            if crossfit_enabled:
                fold_raw = global_fold_gradient_sums[layer_idx] / (
                    global_fold_rollout_counts.clamp_min(1.0).unsqueeze(-1)
                )
                fold_vectors = self._normalize_steering_vectors(
                    fold_raw, steering_config.get("normalize")
                ).to(torch.float32)
                source_fold_vectors[layer_idx] = fold_vectors.detach()
                source_fold_raw_norms.append(fold_raw.norm(dim=-1))
                source_fold_vector_norms.append(fold_vectors.norm(dim=-1))
            caa_sums = global_caa_class_sums[layer_idx]
            caa_weights = global_caa_class_weights[layer_idx]
            caa_raw = (
                caa_sums[0] / caa_weights[0].clamp_min(1.0)
                - caa_sums[1] / caa_weights[1].clamp_min(1.0)
            ).unsqueeze(0)
            caa_reference = self._normalize_steering_vectors(
                caa_raw, steering_config.get("normalize")
            ).to(torch.float32)
            caa_reference_vectors[layer_idx] = caa_reference.detach()
            gradient_caa_cosines.append(
                torch.nn.functional.cosine_similarity(
                    vector, caa_reference, dim=-1, eps=1e-6
                )
            )

        all_raw_norms = torch.cat(raw_norms)
        all_vector_norms = torch.cat(vector_norms)
        all_source_fold_raw_norms = (
            torch.cat(source_fold_raw_norms)
            if source_fold_raw_norms
            else torch.zeros(
                len(selected_layers) * 2, dtype=torch.float32, device=device
            )
        )
        all_source_fold_vector_norms = (
            torch.cat(source_fold_vector_norms)
            if source_fold_vector_norms
            else torch.zeros(
                len(selected_layers) * 2, dtype=torch.float32, device=device
            )
        )
        full_available = bool(
            global_nonzero_advantage_count.item() > 0
            and (all_raw_norms > 1e-6).any().item()
        )
        source_fold_available = global_fold_nonzero_advantage_counts > 0
        if source_fold_raw_norms:
            layer_fold_nonzero = torch.stack(source_fold_raw_norms) > 1e-6
            source_fold_available = source_fold_available & layer_fold_nonzero.any(dim=0)
        target_fold_available = source_fold_available.index_select(
            0, torch.tensor([1, 0], dtype=torch.long, device=device)
        )
        target_fold_vectors = {
            layer_idx: fold_vectors.index_select(
                0, torch.tensor([1, 0], dtype=torch.long, device=fold_vectors.device)
            )
            for layer_idx, fold_vectors in source_fold_vectors.items()
        }
        fold_swap_indices = (
            torch.arange(
                len(selected_layers) * 2, dtype=torch.long, device=device
            )
            .reshape(len(selected_layers), 2)[:, [1, 0]]
            .reshape(-1)
        )
        target_fold_raw_norms = all_source_fold_raw_norms.index_select(
            0, fold_swap_indices
        )
        target_fold_vector_norms = all_source_fold_vector_norms.index_select(
            0, fold_swap_indices
        )
        steering_scale = abs(float(steering_config.get("scale", 1.0)))
        max_cross_rank_error = torch.stack(cross_rank_errors).max().item()
        directional_derivative = all_raw_norms.sum().item()
        all_gradient_caa_cosines = torch.cat(gradient_caa_cosines)
        metrics = {
            "actor/opsd_steering_layer_count": float(len(selected_layers)),
            "actor/opsd_steering_candidate_mean": float(global_rollout_count.item()),
            "actor/opsd_steering_positive_mean": float(global_outcome_counts[0].item()),
            "actor/opsd_steering_negative_mean": float(global_outcome_counts[1].item()),
            "actor/opsd_steering_active_rate": float(full_available),
            "actor/opsd_steering_vector_norm_mean": all_vector_norms.mean().item(),
            "actor/opsd_steering_vector_norm_max": all_vector_norms.max().item(),
            "actor/opsd_steering_raw_vector_norm_mean": all_raw_norms.mean().item(),
            "actor/opsd_steering_raw_vector_norm_max": all_raw_norms.max().item(),
            "actor/opsd_steering_applied_vector_norm_mean": (
                all_vector_norms * steering_scale
            ).mean().item(),
            "actor/opsd_steering_applied_vector_norm_max": (
                all_vector_norms * steering_scale
            ).max().item(),
            "actor/opsd_steering_zero_vector_rate": float(
                (all_raw_norms <= 1e-6).float().mean().item()
            ),
            "actor/opsd_steering_per_rollout_normalization": 1.0,
            "actor/opsd_steering_fp32_accumulation": 1.0,
            "actor/opsd_steering_global_batch_scope": 1.0,
            "actor/opsd_steering_global_positive_rollouts": float(
                global_outcome_counts[0].item()
            ),
            "actor/opsd_steering_global_negative_rollouts": float(
                global_outcome_counts[1].item()
            ),
            "actor/opsd_steering_global_positive_response_tokens": float(
                global_outcome_response_tokens[0].item()
            ),
            "actor/opsd_steering_global_negative_response_tokens": float(
                global_outcome_response_tokens[1].item()
            ),
            "actor/opsd_steering_global_vector_cross_rank_max_abs_error": float(
                max_cross_rank_error
            ),
            "actor/opsd_policy_gradient_objective_mean": float(
                (global_objective_sum / rollout_denominator).item()
            ),
            "actor/opsd_policy_gradient_nonzero_advantage_rollouts": float(
                global_nonzero_advantage_count.item()
            ),
            "actor/opsd_policy_gradient_directional_derivative": float(
                directional_derivative
            ),
            "actor/opsd_policy_gradient_parameter_grad_tensors": float(
                materialized_parameter_grads
            ),
            "actor/opsd_policy_gradient_caa_cosine_mean": float(
                all_gradient_caa_cosines.mean().item()
            ),
            "actor/opsd_policy_gradient_caa_cosine_min": float(
                all_gradient_caa_cosines.min().item()
            ),
            "actor/opsd_gap_crossfit_enabled": float(crossfit_enabled),
            "actor/opsd_gap_crossfit_available_fold0": float(
                target_fold_available[0].item()
            ),
            "actor/opsd_gap_crossfit_available_fold1": float(
                target_fold_available[1].item()
            ),
        }
        audit_details: dict[str, Any] = {
            "caa_scope": "global_batch",
            "activation_aggregation": "per_rollout",
            "gradient_objective": "grpo_advantage",
            "gradient_aggregation": "per_rollout",
            "accumulation_dtype": "float32",
            "source_mode": "policy_gradient",
            "selected_layers": selected_layers,
            "local_rollout_count": local_rollout_count,
            "global_rollout_count": global_rollout_count,
            "local_nonzero_advantage_count": local_nonzero_advantage_count,
            "global_nonzero_advantage_count": global_nonzero_advantage_count,
            "local_response_token_count": local_response_token_count,
            "global_response_token_count": global_response_token_count,
            "local_objective_sum": local_objective_sum,
            "global_objective_sum": global_objective_sum,
            "local_gradient_sums": audit_local_gradient_sums,
            "global_gradient_sums": global_gradient_sums,
            "local_fold_gradient_sums": audit_local_fold_gradient_sums,
            "global_fold_gradient_sums": global_fold_gradient_sums,
            "local_caa_class_sums": audit_local_caa_class_sums,
            "local_caa_class_weights": audit_local_caa_class_weights,
            "global_caa_class_sums": global_caa_class_sums,
            "global_caa_class_weights": global_caa_class_weights,
            "caa_reference_vectors": caa_reference_vectors,
            "gradient_caa_cosines": all_gradient_caa_cosines,
            "local_rollout_counts": local_outcome_counts,
            "global_rollout_counts": global_outcome_counts,
            "local_response_token_counts": local_outcome_response_tokens,
            "global_response_token_counts": global_outcome_response_tokens,
            "global_fold_rollout_counts": global_fold_outcome_counts,
            "global_fold_total_rollout_counts": global_fold_rollout_counts,
            "global_fold_nonzero_advantage_counts": global_fold_nonzero_advantage_counts,
            "steering_vectors": {
                layer_idx: vector.detach().clone()
                for layer_idx, vector in steering_vectors.items()
            },
            "raw_vector_norms": {
                layer_idx: raw_norm.detach()
                for layer_idx, raw_norm in zip(selected_layers, raw_norms)
            },
            "vector_norms": {
                layer_idx: vector_norm.detach()
                for layer_idx, vector_norm in zip(selected_layers, vector_norms)
            },
            "applied_vector_norms": {
                layer_idx: (vector_norm * steering_scale).detach()
                for layer_idx, vector_norm in zip(selected_layers, vector_norms)
            },
            "vector_dtype": "float32",
            "cross_rank_max_abs_error": float(max_cross_rank_error),
            "max_advantage_deviation": global_max_advantage_deviation,
            "parameter_grad_tensor_count": int(materialized_parameter_grads),
            "nonzero_parameter_grad_count": int(nonzero_parameter_grads),
            "directional_derivative": float(directional_derivative),
            "crossfit_source_fold_for_target": torch.tensor(
                [1, 0], dtype=torch.int64, device=device
            ),
            "crossfit_global_fold_rollout_counts": global_fold_outcome_counts,
            "crossfit_available": target_fold_available,
            "crossfit_raw_vector_norms": target_fold_raw_norms,
            "crossfit_vector_norms": target_fold_vector_norms,
        }
        crossfit_state = None
        if crossfit_enabled:
            crossfit_state = {
                "vectors": target_fold_vectors,
                "available": target_fold_available,
                "source_fold_for_target": torch.tensor(
                    [1, 0], dtype=torch.int64, device=device
                ),
                "global_fold_rollout_counts": global_fold_outcome_counts,
                "raw_vector_norms": target_fold_raw_norms,
                "vector_norms": target_fold_vector_norms,
            }
        return (
            steering_vectors if full_available else None,
            metrics,
            audit_details,
            crossfit_state,
        )

    @staticmethod
    def _normalize_steering_vectors(
        vectors: torch.Tensor, normalize: str | None
    ) -> torch.Tensor:
        if normalize is None:
            return vectors
        if normalize == "unit_norm":
            return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if normalize == "rms":
            return vectors / vectors.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        raise ValueError(f"Unsupported steering normalize mode: {normalize}")

    def _build_steering_apply_hooks(
        self,
        module: torch.nn.Module,
        *,
        steering_vectors: dict[int, torch.Tensor],
        steering_scale: float,
        steering_apply_mask: torch.Tensor,
        steering_attention_mask: torch.Tensor,
        expected_total_layers: int | None = None,
        expected_layer_indices: list[int] | None = None,
    ) -> list[torch.utils.hooks.RemovableHandle]:
        all_layers = find_transformer_layers(module)
        if expected_total_layers is not None and len(all_layers) != expected_total_layers:
            raise ValueError(
                "Steering apply-hook transformer depth violates the configured contract: "
                f"discovered={len(all_layers)} expected={expected_total_layers}"
            )
        selected_indices = sorted(steering_vectors)
        if expected_layer_indices is not None and selected_indices != list(expected_layer_indices):
            raise ValueError(
                "Steering apply-hook layer indexes violate the configured contract: "
                f"selected={selected_indices} expected={list(expected_layer_indices)}"
            )
        missing = [index for index in selected_indices if index not in all_layers]
        if missing:
            raise ValueError(f"Steering apply-hook layers are absent from the model: {missing}")
        layer_modules = {index: all_layers[index] for index in selected_indices}
        handles = []
        for layer_idx, vectors in steering_vectors.items():
            handles.append(
                layer_modules[layer_idx].register_forward_hook(
                    self._make_steering_apply_hook(
                        vectors,
                        steering_scale,
                        steering_apply_mask,
                        steering_attention_mask,
                    )
                )
            )
        return handles

    @staticmethod
    def _make_steering_apply_hook(
        vectors: torch.Tensor,
        steering_scale: float,
        steering_apply_mask: torch.Tensor,
        steering_attention_mask: torch.Tensor,
    ):
        def hook(_module, _inputs, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            apply_mask = steering_apply_mask.to(device=hidden_states.device).bool()
            attention_mask = steering_attention_mask.to(
                device=hidden_states.device
            ).bool()
            if apply_mask.shape != attention_mask.shape:
                raise RuntimeError(
                    "Steering apply/attention mask shape mismatch: "
                    f"{tuple(apply_mask.shape)} vs {tuple(attention_mask.shape)}"
                )
            if torch.any(apply_mask & ~attention_mask):
                raise RuntimeError("Steering apply mask selected a non-attended token")
            vector = vectors.to(device=hidden_states.device, dtype=hidden_states.dtype)
            if hidden_states.dim() != 3:
                raise RuntimeError(
                    f"OPSD steering expects rank-3 hidden states, got {tuple(hidden_states.shape)}"
                )
            # Batch-global CAA deliberately constructs one [1, H] vector. It
            # is shared by every target rollout in this optimizer batch.
            if vector.size(0) == 1 and apply_mask.size(0) > 1:
                vector = vector.expand(apply_mask.size(0), -1)
            if (
                hidden_states.size(0) == vector.size(0)
                and hidden_states.size(1) == apply_mask.size(1)
            ):
                delta = apply_mask.to(hidden_states.dtype).unsqueeze(-1) * vector.unsqueeze(1)
            elif hidden_states.size(0) == 1:
                full_token_vectors = vector.unsqueeze(1).expand(
                    vector.size(0), apply_mask.size(1), vector.size(-1)
                ) * apply_mask.to(vector.dtype).unsqueeze(-1)
                token_vectors = full_token_vectors[attention_mask]
                if token_vectors.size(0) != hidden_states.size(1):
                    raise RuntimeError(
                        "Packed steering token count mismatch: "
                        f"nonpad_vectors={token_vectors.size(0)} hidden={hidden_states.size(1)}"
                    )
                delta = token_vectors.unsqueeze(0)
            else:
                raise RuntimeError(
                    "Unsupported steering hidden layout: "
                    f"hidden={tuple(hidden_states.shape)} vector={tuple(vector.shape)} "
                    f"mask={tuple(apply_mask.shape)}"
                )
            steered_hidden = hidden_states + steering_scale * delta
            if isinstance(output, tuple):
                return (steered_hidden, *output[1:])
            return steered_hidden

        return hook

    def _forward_opsd_branch(
        self,
        micro_batch: dict[str, torch.Tensor],
        *,
        temperature: float,
        input_prefix: str,
        module: torch.nn.Module | None = None,
        track_grad: bool,
        use_remove_padding: bool | None = None,
        steering_vectors: dict[int, torch.Tensor] | None = None,
        steering_scale: float = 1.0,
        steering_apply_mask: torch.Tensor | None = None,
        steering_expected_total_layers: int | None = None,
        steering_expected_layer_indices: list[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run the standard actor forward on actor- or teacher-prefixed inputs.

        This intentionally delegates to ``DataParallelPPOActor`` so prompt
        padding removal, fused log-prob handling, and sequence-parallel padding
        stay identical to the default pathway. OPSD no longer has a bespoke
        right/left-padding implementation.
        """

        if "multi_modal_inputs" in micro_batch:
            raise NotImplementedError("OPSD does not support multi-modal inputs yet.")

        forward_batch = {
            "input_ids": micro_batch[f"{input_prefix}input_ids"],
            "attention_mask": micro_batch[f"{input_prefix}attention_mask"],
            "position_ids": micro_batch[f"{input_prefix}position_ids"],
            "responses": micro_batch["responses"],
        }
        for key in ("response_mask", "uid", "pad_token_id"):
            if key in micro_batch:
                forward_batch[key] = micro_batch[key]

        selected_module = self.actor_module if module is None else module
        steering_handles = []
        if steering_vectors:
            if steering_apply_mask is None:
                steering_apply_mask = forward_batch["attention_mask"].bool()
            steering_handles = self._build_steering_apply_hooks(
                selected_module,
                steering_vectors=steering_vectors,
                steering_scale=steering_scale,
                steering_apply_mask=steering_apply_mask,
                steering_attention_mask=forward_batch["attention_mask"],
                expected_total_layers=steering_expected_total_layers,
                expected_layer_indices=steering_expected_layer_indices,
            )
        grad_context = nullcontext() if track_grad else torch.no_grad()
        try:
            with grad_context:
                outputs = super()._forward_micro_batch(
                    forward_batch,
                    temperature=temperature,
                    calculate_entropy=False,
                    actor_module=selected_module,
                    use_remove_padding=use_remove_padding,
                )
        finally:
            for handle in steering_handles:
                handle.remove()
        return {"log_probs": outputs["log_probs"]}

    def _should_debug_print(self, opsd_config: dict) -> bool:
        interval = int(opsd_config.get("debug_print_interval", 0) or 0)
        if interval <= 0:
            return False
        self._opsd_update_step = getattr(self, "_opsd_update_step", 0) + 1
        if self._opsd_update_step % interval != 0:
            return False
        return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0

    @staticmethod
    def _audit_rank() -> int:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank()
        return 0

    def _audit_ledger_path(self, audit_config: dict[str, Any], global_step: int) -> Path:
        output_dir = audit_config.get("output_dir")
        if not output_dir:
            raise ValueError("OPSD audit requires a resolved output_dir from RayOPSDTrainer")
        return Path(str(output_dir)) / f"step_{global_step:06d}" / f"rank_{self._audit_rank():04d}.jsonl"

    def _token_kl_ledger_path(self, config: dict[str, Any], global_step: int) -> Path:
        output_dir = config.get("output_dir")
        if not output_dir:
            raise ValueError(
                "OPSD token reverse-KL logging requires a resolved output_dir from RayOPSDTrainer"
            )
        return (
            Path(str(output_dir))
            / f"step_{global_step:06d}"
            / f"rank_{self._audit_rank():04d}.jsonl"
        )

    def _gap_ledger_path(self, config: dict[str, Any], global_step: int) -> Path:
        output_dir = config.get("output_dir")
        if not output_dir:
            raise ValueError("OPSD gap diagnostics require a resolved output_dir")
        return (
            Path(str(output_dir))
            / f"step_{global_step:06d}"
            / f"rank_{self._audit_rank():04d}.jsonl"
        )

    @staticmethod
    def _audit_global_mean(value: float, *, dp_group=None) -> float:
        tensor = torch.tensor(float(value), dtype=torch.float64, device=get_device_id())
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=dp_group)
            tensor /= torch.distributed.get_world_size(group=dp_group)
        return tensor.item()

    def _validate_audit_batch(self, data: DataProto) -> dict[str, Any]:
        return validate_opsd_layout(
            input_ids=data.batch["input_ids"],
            attention_mask=data.batch["attention_mask"],
            teacher_input_ids=data.batch["teacher_input_ids"],
            teacher_attention_mask=data.batch["teacher_attention_mask"],
            responses=data.batch["responses"],
            response_attention_mask=data.batch["response_attention_mask"],
            response_mask=data.batch["response_mask"],
            distill_mask=data.batch["opsd_distill_mask"],
            teacher_sft_mask=data.batch.get("opsd_teacher_sft_mask"),
            position_ids=data.batch["position_ids"],
            teacher_position_ids=data.batch["teacher_position_ids"],
        )

    def _reference_forward_audit(
        self,
        *,
        model_inputs: dict[str, torch.Tensor],
        production_log_probs: torch.Tensor,
        input_prefix: str,
        module: torch.nn.Module,
        production_use_remove_padding: bool,
        temperature: float,
        audit_config: dict[str, Any],
        steering_vectors: dict[int, torch.Tensor] | None = None,
        steering_scale: float = 1.0,
        steering_expected_total_layers: int | None = None,
        steering_expected_layer_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Compare production selection with dense and compact no-pad oracles."""

        input_ids = model_inputs[f"{input_prefix}input_ids"][:1]
        attention_mask = model_inputs[f"{input_prefix}attention_mask"][:1]
        position_ids = model_inputs[f"{input_prefix}position_ids"][:1]
        responses = model_inputs["responses"][:1]
        response_attention_mask = model_inputs["response_attention_mask"][:1].bool()
        valid_response_length = int(response_attention_mask.sum().item())
        if valid_response_length <= 0:
            return {"skipped": "sample has no attended response tokens"}

        audit_steering_vectors = (
            None
            if not steering_vectors
            else {layer_idx: vectors[:1] for layer_idx, vectors in steering_vectors.items()}
        )

        def run_audit_forward(
            forward_batch: dict[str, torch.Tensor], *, use_remove_padding: bool
        ) -> dict[str, torch.Tensor]:
            handles = []
            if audit_steering_vectors:
                reference_steering_mask = self._build_response_only_steering_mask(
                    forward_batch["attention_mask"],
                    forward_batch["attention_mask"][:, -forward_batch["responses"].size(-1) :],
                )
                handles = self._build_steering_apply_hooks(
                    module,
                    steering_vectors=audit_steering_vectors,
                    steering_scale=steering_scale,
                    steering_apply_mask=reference_steering_mask,
                    steering_attention_mask=forward_batch["attention_mask"],
                    expected_total_layers=steering_expected_total_layers,
                    expected_layer_indices=steering_expected_layer_indices,
                )
            try:
                return super(OPSDDataParallelPPOActor, self)._forward_micro_batch(
                    forward_batch,
                    temperature=temperature,
                    calculate_entropy=False,
                    actor_module=module,
                    use_remove_padding=use_remove_padding,
                )
            finally:
                for handle in handles:
                    handle.remove()

        # Keep the production train/eval mode. Switching modes here disables
        # gradient checkpointing in Transformers and can introduce a much
        # larger comparison delta than padding itself.
        with torch.no_grad():
            dense_outputs = run_audit_forward(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                    "responses": responses,
                    "pad_token_id": model_inputs.get("pad_token_id", 0),
                },
                use_remove_padding=False,
            )

            compact_ids = input_ids[0][attention_mask[0].bool()].unsqueeze(0)
            compact_responses = responses[:, :valid_response_length]
            compact_attention = torch.ones_like(compact_ids)
            compact_positions = torch.arange(
                compact_ids.shape[-1], device=compact_ids.device, dtype=position_ids.dtype
            ).unsqueeze(0)
            compact_outputs = run_audit_forward(
                {
                    "input_ids": compact_ids,
                    "attention_mask": compact_attention,
                    "position_ids": compact_positions,
                    "responses": compact_responses,
                    "pad_token_id": model_inputs.get("pad_token_id", 0),
                },
                use_remove_padding=False,
            )

            pad_token_id = int(model_inputs.get("pad_token_id", 0) or 0)
            extra_pad = torch.full((1, 1), pad_token_id, dtype=compact_ids.dtype, device=compact_ids.device)
            extra_pad_mask = torch.zeros(
                (1, 1), dtype=compact_attention.dtype, device=compact_attention.device
            )

            left_padded_ids = torch.cat([extra_pad, compact_ids], dim=-1)
            left_padded_attention = torch.cat([extra_pad_mask, compact_attention], dim=-1)
            left_padded_positions = torch.clamp(
                left_padded_attention.long().cumsum(dim=-1) - 1, min=0
            )
            left_padded_outputs = run_audit_forward(
                {
                    "input_ids": left_padded_ids,
                    "attention_mask": left_padded_attention,
                    "position_ids": left_padded_positions.to(position_ids.dtype),
                    "responses": compact_responses,
                    "pad_token_id": pad_token_id,
                },
                use_remove_padding=production_use_remove_padding,
            )

            # Add a deliberately masked response token. This exercises the
            # zeros->ones->zeros topology even when every real smoke rollout
            # reaches max_new_tokens and therefore contains no natural right
            # padding.
            right_padded_ids = torch.cat([compact_ids, extra_pad], dim=-1)
            right_padded_attention = torch.cat([compact_attention, extra_pad_mask], dim=-1)
            right_padded_positions = torch.clamp(
                right_padded_attention.long().cumsum(dim=-1) - 1, min=0
            )
            right_padded_responses = torch.cat([compact_responses, extra_pad], dim=-1)
            right_padded_outputs = run_audit_forward(
                {
                    "input_ids": right_padded_ids,
                    "attention_mask": right_padded_attention,
                    "position_ids": right_padded_positions.to(position_ids.dtype),
                    "responses": right_padded_responses,
                    "pad_token_id": pad_token_id,
                },
                use_remove_padding=production_use_remove_padding,
            )

        production = production_log_probs[:1, :valid_response_length].detach().float()
        dense = dense_outputs["log_probs"][:, :valid_response_length].detach().float()
        compact = compact_outputs["log_probs"].detach().float()
        left_padded = left_padded_outputs["log_probs"].detach().float()
        right_padded = right_padded_outputs["log_probs"][:, :valid_response_length].detach().float()

        comparisons = {}
        failures = []
        diagnostic_warnings = []
        for name, candidate in (
            ("dense", dense),
            ("compact", compact),
            ("extra_left_pad", left_padded),
            ("extra_right_pad", right_padded),
        ):
            error = (production - candidate).abs()
            if name == "dense":
                max_abs_tolerance = float(audit_config.get("dense_forward_max_abs_error", 0.75))
                mean_abs_tolerance = float(audit_config.get("dense_forward_mean_abs_error", 0.03))
                tolerance_class = "dense_cross_kernel"
            else:
                max_abs_tolerance = float(audit_config["forward_max_abs_error"])
                mean_abs_tolerance = float(audit_config["forward_mean_abs_error"])
                tolerance_class = "padding_invariance"
            passed = error.max().item() <= max_abs_tolerance and error.mean().item() <= mean_abs_tolerance
            # The dense candidate intentionally switches away from the
            # production remove-padding kernel. It is useful for surfacing
            # cross-kernel numerical drift, but it is not a padding oracle:
            # the compact and extra-PAD candidates below exercise the actual
            # production kernel and are the fail-fast correctness checks.
            # A dense mismatch therefore remains visible as WARN unless a
            # caller explicitly opts into dense_forward_fail_fast.
            required = name != "dense" or bool(audit_config.get("dense_forward_fail_fast", False))
            comparisons[name] = {
                "max_abs_error": error.max().item(),
                "mean_abs_error": error.mean().item(),
                "max_abs_tolerance": max_abs_tolerance,
                "mean_abs_tolerance": mean_abs_tolerance,
                "tolerance_class": tolerance_class,
                "status": "PASS" if passed else ("FAIL" if required else "WARN"),
                "required": required,
                "candidate_log_probs": candidate,
            }
            if not passed:
                message = f"{name}: max_abs={error.max().item():.6g}, mean_abs={error.mean().item():.6g}"
                if required:
                    failures.append(message)
                else:
                    diagnostic_warnings.append(message)
        dense_compact_error = (dense - compact).abs()
        oracle_comparisons = {
            "dense_vs_compact": {
                "max_abs_error": dense_compact_error.max().item(),
                "mean_abs_error": dense_compact_error.mean().item(),
                "max_abs_tolerance": float(audit_config.get("dense_forward_max_abs_error", 0.75)),
                "mean_abs_tolerance": float(audit_config.get("dense_forward_mean_abs_error", 0.03)),
            }
        }
        if failures and audit_config.get("fail_fast", True):
            raise RuntimeError(
                f"OPSD {input_prefix or 'actor'} forward audit failed: " + "; ".join(failures)
            )
        return {
            "valid_response_length": valid_response_length,
            "production_use_remove_padding": production_use_remove_padding,
            "production_log_probs": production,
            "comparisons": comparisons,
            "oracle_comparisons": oracle_comparisons,
            "status": "PASS" if not failures else "FAIL",
            "failures": failures,
            "diagnostic_warnings": diagnostic_warnings,
        }

    @GPUMemoryLogger(role="opsd dp actor", logger=logger)
    def update_policy(self, data: DataProto, dp_group=None, same_micro_num_in_dp: bool = True):
        opsd_config = data.meta_info.get("opsd_config")
        if not opsd_config or not opsd_config.get("enable", False):
            self._actor_optimizer_stepped = True
            return super().update_policy(data, dp_group=dp_group, same_micro_num_in_dp=same_micro_num_in_dp)

        if self.config.use_dynamic_bsz:
            raise NotImplementedError("OPSD does not support actor.use_dynamic_bsz yet.")
        if self.config.use_kl_loss:
            raise NotImplementedError("OPSD does not support actor.use_kl_loss yet.")
        if opsd_config.get("distill_loss") != "sampled_reverse_kl":
            raise ValueError("OPSD actor supports only sampled_reverse_kl; top-k and full-vocabulary JSD are disabled.")
        if "global_steps" not in data.meta_info:
            raise KeyError("OPSD requires data.meta_info['global_steps'] for unambiguous warmup semantics.")

        temperature = data.meta_info["temperature"]
        pad_token_id = data.meta_info.get("pad_token_id", 0)
        global_steps = int(data.meta_info["global_steps"])
        audit_config = data.meta_info.get("opsd_audit_config", {"enabled": False})
        audit_active = audit_is_enabled(audit_config, global_steps)
        token_kl_logging_config = data.meta_info.get(
            "opsd_token_kl_logging_config", {"enabled": False}
        )
        token_kl_logging_active = token_kl_logging_is_enabled(
            token_kl_logging_config, global_steps
        )
        gap_diagnostics_config = data.meta_info.get(
            "opsd_gap_diagnostics_config", {"enabled": False}
        )
        gap_diagnostics_active = gap_diagnostics_is_enabled(
            gap_diagnostics_config, global_steps
        )
        mode = opsd_config["mode"]
        actor_objective = opsd_config.get("actor_objective", "direct_reverse_kl")
        valid_actor_objectives = {
            "direct_reverse_kl",
            "negative_kl_advantage",
            "grpo_advantage_reweighting",
        }
        if actor_objective not in valid_actor_objectives:
            raise ValueError(
                f"Unsupported OPSD actor_objective={actor_objective!r}; "
                f"expected one of {sorted(valid_actor_objectives)}"
            )
        teacher_model = self._teacher_model_name(opsd_config)
        mix_weight = float(opsd_config["mix_weight"])
        teacher_sft_weight_config = float(opsd_config.get("teacher_sft_weight", 0.0) or 0.0)
        teacher_sft_enabled = teacher_sft_weight_config > 0.0
        advantage_shaping_config = opsd_config.get("advantage_shaping", {}) or {}
        advantage_shaping_enabled = actor_objective == "grpo_advantage_reweighting"
        if bool(advantage_shaping_config.get("enable", False)) != advantage_shaping_enabled:
            raise ValueError(
                "advantage_shaping.enable must match actor_objective=grpo_advantage_reweighting"
            )
        negative_kl_advantage_enabled = actor_objective == "negative_kl_advantage"
        steering_conditioning = (
            opsd_config.get("teacher_source") == "sdpo_success_rollout"
            and opsd_config.get("sdpo_conditioning_mode", "prompt_append") == "steering"
        )
        steering_config = opsd_config.get("steering", {}) or {}
        steering_source_mode = steering_config.get("source_mode", "caa")
        caa_scope = steering_config.get("caa_scope", "same_prompt")
        if caa_scope not in {"same_prompt", "global_batch"}:
            raise ValueError(f"Unsupported opsd.steering.caa_scope={caa_scope!r}")
        if caa_scope == "global_batch" and steering_source_mode not in {
            "caa",
            "policy_gradient",
        }:
            raise ValueError(
                "global_batch steering requires source_mode=caa or policy_gradient"
            )
        if gap_diagnostics_active and (
            not steering_conditioning or caa_scope != "global_batch"
        ):
            raise ValueError(
                "steering gap diagnostics require global_batch steering"
            )
        steering_scale = float(steering_config.get("scale", 1.0))
        rlvr_warmup_steps = int(opsd_config.get("rlvr_warmup_steps", 0) or 0)
        # VERL's first parameter update is global step 1. This definition gives
        # exactly N teacher-RLVR-only updates for rlvr_warmup_steps=N.
        rlvr_only_warmup = mode == "opsd_rlvr" and 1 <= global_steps <= rlvr_warmup_steps

        if mode == "opsd_rlvr" and teacher_model not in {"actor", "separate"}:
            raise ValueError("opsd_rlvr requires teacher_model=actor or teacher_model=separate.")
        if teacher_model == "separate" and self.scaler is not None:
            raise NotImplementedError("Separate OPSD teacher optimization currently requires bf16/fp32, not fp16.")
        if teacher_sft_enabled and (mode != "opsd_rlvr" or teacher_model != "separate"):
            raise ValueError("Teacher SFT requires opsd_rlvr with a separately optimized teacher.")
        if teacher_sft_enabled and opsd_config.get("teacher_source") != "ground_truth":
            raise ValueError("Teacher SFT requires a ground-truth-conditioned teacher prompt.")
        if steering_conditioning:
            if teacher_model != "actor":
                raise ValueError("Steering-vector conditioning requires teacher_model=actor")
            if teacher_sft_enabled:
                raise ValueError("Steering-vector OPSD forbids teacher SFT")
            if actor_objective in {"direct_reverse_kl", "negative_kl_advantage"} and mode != "opsd":
                raise ValueError(f"Steering actor_objective={actor_objective} requires mode=opsd")
            if actor_objective == "grpo_advantage_reweighting" and mode != "opsd_rlvr":
                raise ValueError(
                    "Steering actor_objective=grpo_advantage_reweighting requires mode=opsd_rlvr"
                )
            if steering_config.get("apply_positions", "all_nonpad") != "response_only":
                raise ValueError("Strict steering-vector OPSD requires apply_positions=response_only")
            if bool(steering_config.get("strict_contract", False)):
                strict_values = {
                    "correct_rollout_aggregation": (
                        steering_config.get("correct_rollout_aggregation"),
                        "all",
                    ),
                    "activation_aggregation": (
                        steering_config.get("activation_aggregation"),
                        "per_rollout",
                    ),
                    "normalize": (steering_config.get("normalize"), "unit_norm"),
                    "apply_positions": (
                        steering_config.get("apply_positions"),
                        "response_only",
                    ),
                    "detach_vectors": (steering_config.get("detach_vectors"), True),
                    "expected_model_path": (
                        steering_config.get("expected_model_path"),
                        "/hf_models/Qwen3-1.7B",
                    ),
                    "actor_model_path": (
                        steering_config.get("actor_model_path"),
                        "/hf_models/Qwen3-1.7B",
                    ),
                    "expected_total_layers": (
                        steering_config.get("expected_total_layers"),
                        28,
                    ),
                    "expected_layer_indices": (
                        steering_config.get("expected_layer_indices"),
                        [9, 10],
                    ),
                    "sdpo_distill_only_failed": (
                        opsd_config.get("sdpo_distill_only_failed"),
                        False,
                    ),
                    "distill_max_response_tokens": (
                        opsd_config.get("distill_max_response_tokens"),
                        None,
                    ),
                    "balance_mode": (opsd_config.get("balance_mode"), "none"),
                    "rlvr_backward_scale": (
                        float(opsd_config.get("rlvr_backward_scale", 0.0)),
                        0.0,
                    ),
                    "rlvr_warmup_steps": (rlvr_warmup_steps, 0),
                }
                if steering_source_mode not in {"caa", "policy_gradient"}:
                    strict_values["source_mode"] = (
                        steering_source_mode,
                        "caa or policy_gradient",
                    )
                if steering_source_mode == "policy_gradient":
                    strict_values.update(
                        {
                            "caa_scope": (caa_scope, "global_batch"),
                            "gradient_objective": (
                                steering_config.get(
                                    "gradient_objective", "grpo_advantage"
                                ),
                                "grpo_advantage",
                            ),
                            "gradient_aggregation": (
                                steering_config.get(
                                    "gradient_aggregation", "per_rollout"
                                ),
                                "per_rollout",
                            ),
                        }
                    )
                if actor_objective == "grpo_advantage_reweighting":
                    strict_values.update(
                        {
                            "mode": (mode, "opsd_rlvr"),
                            "distill_backward_scale": (
                                float(opsd_config.get("distill_backward_scale", 0.0)),
                                0.0,
                            ),
                            "mix_weight": (mix_weight, 1.0),
                            "advantage_shaping.enable": (
                                bool(advantage_shaping_config.get("enable", False)),
                                True,
                            ),
                            "advantage_shaping.normalize": (
                                advantage_shaping_config.get("normalize"),
                                None,
                            ),
                            "advantage_shaping.clip_z": (
                                advantage_shaping_config.get("clip_z"),
                                None,
                            ),
                        }
                    )
                else:
                    strict_values.update(
                        {
                            "mode": (mode, "opsd"),
                            "distill_backward_scale": (
                                float(opsd_config.get("distill_backward_scale", 1.0)),
                                1.0,
                            ),
                            "advantage_shaping.enable": (
                                bool(advantage_shaping_config.get("enable", False)),
                                False,
                            ),
                        }
                    )
                mismatches = {
                    name: values for name, values in strict_values.items() if values[0] != values[1]
                }
                if steering_scale <= 0.0:
                    mismatches["scale"] = (
                        steering_scale,
                        "finite positive calibration coefficient",
                    )
                if mismatches:
                    raise ValueError(
                        "Strict steering-vector OPSD contract was bypassed in the worker; "
                        f"mismatches={mismatches}"
                    )
        if advantage_shaping_enabled:
            if mode != "opsd_rlvr" or mix_weight != 1.0:
                raise ValueError("Advantage shaping requires opsd_rlvr with mix_weight=1.0")
            if float(opsd_config.get("distill_backward_scale", 1.0)) != 0.0:
                raise ValueError("Advantage shaping forbids a reverse-KL distillation backward pass")
            if opsd_config.get("balance_mode") != "none":
                raise ValueError("Advantage shaping requires balance_mode=none")
            if teacher_model == "actor" and float(opsd_config.get("rlvr_backward_scale", 0.0)) != 0.0:
                raise ValueError("Shared-teacher advantage shaping forbids teacher-branch RLVR")
        if self.config.ppo_epochs != 1:
            raise ValueError(
                "OPSD currently requires ppo_epochs=1 so rollout samples are not reused "
                "after the learner changes."
            )

        self.actor_module.train()
        teacher_module = self._get_distill_teacher_module(opsd_config)
        if teacher_model == "separate":
            teacher_module.train()
        elif teacher_module is not self.actor_module:
            teacher_module.eval()

        select_keys = [
            "responses",
            "response_attention_mask",
            "response_mask",
            "opsd_distill_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "teacher_input_ids",
            "teacher_attention_mask",
            "teacher_position_ids",
            "opsd_audit_sample_index",
        ]
        if mode == "opsd_rlvr":
            select_keys.extend(["advantages", "teacher_old_log_probs", "student_behavior_log_probs"])
        elif negative_kl_advantage_enabled:
            select_keys.append("student_behavior_log_probs")
        if steering_conditioning and steering_source_mode == "policy_gradient" and "advantages" not in select_keys:
            select_keys.append("advantages")
        if teacher_sft_enabled:
            select_keys.extend(
                [
                    "opsd_teacher_sft_mask",
                    "opsd_teacher_sft_success_values",
                    "opsd_teacher_sft_success",
                    "opsd_teacher_sft_think_end_exclusive",
                ]
            )
        if steering_conditioning:
            if caa_scope == "global_batch":
                select_keys.append("steering_source_outcome_sign")
                if gap_diagnostics_active:
                    select_keys.extend(
                        [
                            "opsd_gap_crossfit_fold",
                            "opsd_gap_prompt_group",
                            "opsd_gap_prompt_count",
                        ]
                    )
            else:
                select_keys.extend(
                    [
                        "steering_source_input_ids",
                        "steering_source_attention_mask",
                        "steering_source_position_ids",
                        "steering_source_response_mask",
                        "steering_source_candidate_mask",
                        "steering_source_signs",
                        "steering_source_indices",
                    ]
                )
        data = data.select(batch_keys=select_keys)
        if audit_active:
            local_layout_summary = self._validate_audit_batch(data)
            print(
                "[OPSD_AUDIT_WORKER_LAYOUT] "
                f"step={global_steps} rank={self._audit_rank()} status=PASS "
                f"batch_size={local_layout_summary['batch_size']} "
                f"sampled_tokens={local_layout_summary['sampled_response_tokens']} "
                f"rlvr_tokens={local_layout_summary['rlvr_tokens']} "
                f"distill_tokens={local_layout_summary['distill_tokens']} "
                f"sft_tokens={local_layout_summary.get('teacher_sft_tokens', 0)}"
            )
        mini_batches = data.split(self.config.ppo_mini_batch_size)
        if len(mini_batches) != 1:
            raise ValueError(
                "OPSD currently requires one optimizer minibatch per rollout batch; "
                f"got {len(mini_batches)} local minibatches."
            )

        metrics: dict[str, float | list[float]] = {
            "actor/opsd_loss": 0.0,
            "actor/opsd_distill_loss": 0.0,
            "actor/opsd_reverse_kl_surrogate_loss": 0.0,
            "actor/opsd_reverse_kl_estimate": 0.0,
            "actor/opsd_reverse_kl_loss": 0.0,
            "actor/teacher_rlvr_loss": 0.0,
            "actor/teacher_sft_loss": 0.0,
            "actor/student_rlvr_loss": 0.0,
            "actor/student_negative_kl_ppo_loss": 0.0,
        }
        policy_loss_fn = get_policy_loss_fn(self.config.policy_loss.get("loss_mode", "vanilla"))
        debug_this_update = self._should_debug_print(opsd_config)
        debug_printed = False
        actor_stepped_any = False
        teacher_stepped_any = False
        actor_step_attempted = False
        teacher_step_attempted = False
        audit_ledger_path = self._audit_ledger_path(audit_config, global_steps) if audit_active else None
        token_kl_ledger_path = (
            self._token_kl_ledger_path(token_kl_logging_config, global_steps)
            if token_kl_logging_active
            else None
        )
        gap_ledger_path = (
            self._gap_ledger_path(gap_diagnostics_config, global_steps)
            if gap_diagnostics_active
            else None
        )
        gap_local_samples: list[dict[str, Any]] = []
        token_kl_samples_logged = 0
        token_kl_tokens_logged = 0
        audit_microbatch_index = 0
        audit_reference_failures: list[str] = []

        for _ in range(self.config.ppo_epochs):
            for mini_batch in mini_batches:
                self.gradient_accumulation = (
                    self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                )
                micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)
                # Normalize each branch against its exact global optimizer-
                # minibatch denominator. Microbatch contributions are summed;
                # averaging them again would bias variable-length batches.
                distill_global_info = global_aggregation_info(
                    mini_batch.batch["opsd_distill_mask"].to(get_device_id()), dp_group=dp_group
                )
                steering_signal_available = int(distill_global_info["batch_num_tokens"]) > 0
                if steering_conditioning and not steering_signal_available and self._audit_rank() == 0:
                    no_signal_reason = (
                        "no_global_positive_or_negative_class"
                        if caa_scope == "global_batch"
                        else "no_mixed_outcome_prompt_group"
                    )
                    print(
                        "[OPSD_STEERING_NO_SIGNAL] "
                        f"step={global_steps} actor_objective={actor_objective} "
                        f"reason={no_signal_reason}"
                    )
                rlvr_global_info = global_aggregation_info(
                    mini_batch.batch["response_mask"].to(get_device_id()), dp_group=dp_group
                )
                sft_global_info = (
                    global_aggregation_info(
                        mini_batch.batch["opsd_teacher_sft_mask"].to(get_device_id()),
                        dp_group=dp_group,
                    )
                    if teacher_sft_enabled
                    else None
                )
                loss_scale_factor = 1.0

                global_steering_vectors = None
                global_steering_metrics: dict[str, float] = {}
                global_steering_audit: dict[str, Any] = {}
                crossfit_steering_state = None
                if steering_conditioning and caa_scope == "global_batch":
                    extractor = (
                        self._extract_global_batch_policy_gradient_steering_vectors
                        if steering_source_mode == "policy_gradient"
                        else self._extract_global_batch_sdpo_steering_vectors
                    )
                    (
                        global_steering_vectors,
                        global_steering_metrics,
                        global_steering_audit,
                        crossfit_steering_state,
                    ) = extractor(
                        micro_batches,
                        opsd_config=opsd_config,
                        module=teacher_module,
                        use_remove_padding=(
                            self.teacher_use_remove_padding
                            if teacher_module is not self.actor_module
                            else self.use_remove_padding
                        ),
                        dp_group=dp_group,
                        pad_token_id=pad_token_id,
                    )
                    vector_available = global_steering_vectors is not None
                    if (
                        steering_source_mode == "caa"
                        and vector_available != steering_signal_available
                    ):
                        raise RuntimeError(
                            "Global CAA vector availability disagrees with the distillation mask: "
                            f"vector={vector_available} distill={steering_signal_available}"
                        )
                    if self._audit_rank() == 0:
                        counts = global_steering_audit["global_rollout_counts"]
                        print(
                            "[OPSD_GLOBAL_STEERING] "
                            f"step={global_steps} positive_rollouts={int(counts[0].item())} "
                            f"negative_rollouts={int(counts[1].item())} "
                            f"source_mode={steering_source_mode} "
                            f"vector_available={vector_available} "
                            f"layers={global_steering_audit['selected_layers']} "
                            "status=PASS"
                        )

                self.actor_optimizer.zero_grad()
                if self.teacher_optimizer is not None:
                    self.teacher_optimizer.zero_grad()
                actor_has_backward = False
                teacher_has_backward = False

                for micro_batch in micro_batches:
                    audit_microbatch_index += 1
                    micro_batch = micro_batch.to(get_device_id())
                    model_inputs = {**micro_batch.batch, "pad_token_id": pad_token_id}
                    response_mask = model_inputs["response_mask"]
                    distill_mask = model_inputs["opsd_distill_mask"]
                    teacher_sft_mask = model_inputs.get("opsd_teacher_sft_mask")
                    micro_metrics: dict[str, float] = {
                        "actor/rlvr_warmup_active": float(rlvr_only_warmup),
                    }

                    student_outputs = None
                    distill_loss = None
                    distill_token_loss = None
                    reverse_kl_estimate = None
                    reverse_kl_estimate_scalar = None
                    steering_vectors = None
                    steering_audit_details: dict[str, Any] = {}
                    if steering_conditioning:
                        if caa_scope == "global_batch":
                            steering_vectors = global_steering_vectors
                            steering_audit_details = global_steering_audit
                            micro_metrics.update(global_steering_metrics)
                        else:
                            (
                                steering_vectors,
                                steering_metrics,
                                steering_audit_details,
                            ) = self._extract_sdpo_steering_vectors(
                                model_inputs,
                                opsd_config=opsd_config,
                                module=teacher_module,
                                use_remove_padding=(
                                    self.teacher_use_remove_padding
                                    if teacher_module is not self.actor_module
                                    else self.use_remove_padding
                                ),
                            )
                            micro_metrics.update(steering_metrics)
                    steering_apply_mask = None
                    if steering_conditioning:
                        steering_apply_mask = self._build_response_only_steering_mask(
                            model_inputs["teacher_attention_mask"],
                            model_inputs["response_attention_mask"],
                        )
                        expected_steering_tokens = model_inputs[
                            "response_attention_mask"
                        ].bool().sum()
                        if steering_apply_mask.sum() != expected_steering_tokens:
                            raise RuntimeError(
                                "Response-only steering token count does not match the actual response mask"
                            )
                        micro_metrics.update(
                            {
                                "actor/opsd_steering_apply_response_token_count": float(
                                    steering_apply_mask.sum().item()
                                ),
                                "actor/opsd_steering_apply_prompt_token_count": 0.0,
                                "actor/opsd_steering_apply_pad_token_count": 0.0,
                            }
                        )
                    if not rlvr_only_warmup:
                        student_outputs = self._forward_opsd_branch(
                            model_inputs,
                            temperature=temperature,
                            input_prefix="",
                            track_grad=True,
                        )

                    teacher_track_grad = mode == "opsd_rlvr" and (
                        not advantage_shaping_enabled
                        or teacher_sft_enabled
                        or float(opsd_config.get("rlvr_backward_scale", 0.0)) > 0.0
                    )
                    teacher_outputs = self._forward_opsd_branch(
                        model_inputs,
                        temperature=temperature,
                        input_prefix="teacher_",
                        module=teacher_module,
                        track_grad=teacher_track_grad,
                        use_remove_padding=(
                            self.teacher_use_remove_padding
                            if teacher_module is not self.actor_module
                            else self.use_remove_padding
                        ),
                        steering_vectors=steering_vectors,
                        steering_scale=steering_scale,
                        steering_apply_mask=steering_apply_mask,
                        steering_expected_total_layers=steering_config.get(
                            "expected_total_layers"
                        ),
                        steering_expected_layer_indices=steering_config.get(
                            "expected_layer_indices"
                        ),
                    )

                    crossfit_teacher_outputs = None
                    crossfit_available_for_rows = torch.zeros(
                        response_mask.size(0),
                        dtype=torch.bool,
                        device=response_mask.device,
                    )
                    if gap_diagnostics_active:
                        if student_outputs is None:
                            raise RuntimeError(
                                "gap diagnostics require the recomputed current-actor forward"
                            )
                        if bool(gap_diagnostics_config.get("crossfit_enabled", True)):
                            if crossfit_steering_state is None:
                                raise RuntimeError(
                                    "cross-fit gap diagnostics require fold-specific steering vectors"
                                )
                            target_folds = model_inputs["opsd_gap_crossfit_fold"].long()
                            crossfit_available_for_rows = crossfit_steering_state[
                                "available"
                            ].index_select(0, target_folds)
                            crossfit_vectors_for_rows = {
                                layer_idx: fold_vectors.index_select(0, target_folds)
                                for layer_idx, fold_vectors in crossfit_steering_state[
                                    "vectors"
                                ].items()
                            }
                            crossfit_teacher_outputs = self._forward_opsd_branch(
                                model_inputs,
                                temperature=temperature,
                                input_prefix="teacher_",
                                module=teacher_module,
                                track_grad=False,
                                use_remove_padding=(
                                    self.teacher_use_remove_padding
                                    if teacher_module is not self.actor_module
                                    else self.use_remove_padding
                                ),
                                steering_vectors=crossfit_vectors_for_rows,
                                steering_scale=steering_scale,
                                steering_apply_mask=steering_apply_mask,
                                steering_expected_total_layers=steering_config.get(
                                    "expected_total_layers"
                                ),
                                steering_expected_layer_indices=steering_config.get(
                                    "expected_layer_indices"
                                ),
                            )

                        gap_record = build_sequence_gap_log_record(
                            response_attention_mask=model_inputs[
                                "response_attention_mask"
                            ],
                            response_mask=response_mask,
                            actor_log_probs=student_outputs["log_probs"],
                            teacher_log_probs=teacher_outputs["log_probs"],
                            crossfit_teacher_log_probs=(
                                None
                                if crossfit_teacher_outputs is None
                                else crossfit_teacher_outputs["log_probs"]
                            ),
                            crossfit_available=crossfit_available_for_rows,
                            outcome_sign=model_inputs["steering_source_outcome_sign"],
                            crossfit_fold=model_inputs["opsd_gap_crossfit_fold"],
                            prompt_group=model_inputs["opsd_gap_prompt_group"],
                            sample_indices=model_inputs["opsd_audit_sample_index"],
                        )
                        gap_local_samples.extend(gap_record["samples"])
                        if bool(
                            gap_diagnostics_config.get("full_sequence_ledger", True)
                        ):
                            gap_record.update(
                                {
                                    "record_type": "sequence_gap_microbatch",
                                    "global_step": global_steps,
                                    "rank": self._audit_rank(),
                                    "microbatch_index": audit_microbatch_index,
                                    "teacher_source": "production_steered_worker_forward",
                                    "teacher_model": teacher_model,
                                    "caa_scope": caa_scope,
                                    "steering_scale": steering_scale,
                                    "steering_normalize": steering_config.get("normalize"),
                                    "steering_layers": steering_config.get(
                                        "expected_layer_indices"
                                    ),
                                    "crossfit_enabled": bool(
                                        gap_diagnostics_config.get(
                                            "crossfit_enabled", True
                                        )
                                    ),
                                    "crossfit_source_fold_for_target": (
                                        None
                                        if crossfit_steering_state is None
                                        else crossfit_steering_state[
                                            "source_fold_for_target"
                                        ]
                                    ),
                                    "crossfit_global_fold_rollout_counts": (
                                        None
                                        if crossfit_steering_state is None
                                        else crossfit_steering_state[
                                            "global_fold_rollout_counts"
                                        ]
                                    ),
                                    "crossfit_raw_vector_norms": (
                                        None
                                        if crossfit_steering_state is None
                                        else crossfit_steering_state[
                                            "raw_vector_norms"
                                        ]
                                    ),
                                    "crossfit_vector_norms": (
                                        None
                                        if crossfit_steering_state is None
                                        else crossfit_steering_state["vector_norms"]
                                    ),
                                }
                            )
                            append_jsonl(gap_ledger_path, gap_record)

                    policy_advantages = model_inputs.get("advantages")
                    teacher_evidence_scores = None
                    advantage_shaping_mask = None
                    student_rlvr_loss = None
                    if not rlvr_only_warmup:
                        # Always compute the sampled reverse-KL diagnostic,
                        # including score-only advantage-shaping runs where no
                        # reverse-KL term participates in backward. This is the
                        # per-sampled-token quantity log p_student - log p_teacher.
                        reverse_kl_estimate = compute_sampled_reverse_kl_token_estimate(
                            student_outputs["log_probs"], teacher_outputs["log_probs"]
                        )
                        reverse_kl_estimate_scalar = aggregate_token_loss(
                            reverse_kl_estimate.detach(),
                            distill_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                            global_batch_info=distill_global_info,
                        )
                        if advantage_shaping_enabled:
                            (
                                policy_advantages,
                                teacher_evidence_scores,
                                advantage_shaping_mask,
                                shaping_metrics,
                            ) = self._shape_student_advantages(
                                advantages=model_inputs["advantages"],
                                student_log_probs=student_outputs["log_probs"],
                                teacher_log_probs=teacher_outputs["log_probs"],
                                response_mask=response_mask,
                                distill_mask=distill_mask,
                                advantage_shaping_config=advantage_shaping_config,
                            )
                            # These invariants are cheap enough to enforce on
                            # every production update, independently of the
                            # heavyweight JSON audit. Prompt tokens are absent
                            # structurally; PAD/outside-mask values must be
                            # bitwise unchanged, and GRPO sequence mass must be
                            # conserved up to float-reduction error.
                            for invariant_name in (
                                "actor/advantage_shaping_outside_mask_delta_max",
                                "actor/advantage_shaping_pad_delta_max",
                                "actor/advantage_shaping_prompt_token_count",
                                "actor/advantage_shaping_pad_token_count",
                            ):
                                if shaping_metrics[invariant_name] != 0.0:
                                    raise RuntimeError(
                                        f"Advantage-shaping invariant failed: {invariant_name}="
                                        f"{shaping_metrics[invariant_name]}"
                                    )
                            # A GRPO sequence advantage is broadcast over the
                            # response, but computing its masked mean can leave
                            # roundoff at roughly float32 epsilon. Keep exact
                            # checks for PAD/outside-mask preservation and use
                            # the shaping primitive's explicit tolerance only
                            # for this numerical constancy check.
                            sequence_advantage_deviation = shaping_metrics[
                                "actor/advantage_shaping_sequence_advantage_deviation_max"
                            ]
                            if sequence_advantage_deviation > 1e-6:
                                raise RuntimeError(
                                    "Advantage shaping requires one sequence-level GRPO advantage "
                                    "broadcast over every actual response token: "
                                    f"max_deviation={sequence_advantage_deviation}"
                                )
                            conservation_excess = shaping_metrics[
                                "actor/advantage_shaping_conservation_roundoff_excess_max"
                            ]
                            if conservation_excess > 1e-10:
                                raise RuntimeError(
                                    "Advantage shaping exceeded the float32 conservation roundoff bound: "
                                    f"max_error={shaping_metrics['actor/advantage_shaping_response_total_error_max']} "
                                    f"max_roundoff_bound={shaping_metrics['actor/advantage_shaping_conservation_roundoff_bound_max']} "
                                    f"max_excess={conservation_excess}"
                                )
                            configured_delta_cap = advantage_shaping_config.get(
                                "max_delta_fraction"
                            )
                            if configured_delta_cap is not None and shaping_metrics[
                                "actor/advantage_shaping_delta_fraction_abs_max"
                            ] > float(configured_delta_cap) + 1e-5:
                                raise RuntimeError(
                                    "Advantage shaping exceeded max_delta_fraction: "
                                    f"observed={shaping_metrics['actor/advantage_shaping_delta_fraction_abs_max']} "
                                    f"configured={configured_delta_cap}"
                                )
                            micro_metrics.update(shaping_metrics)
                            micro_metrics.update(
                                {
                                    "actor/opsd_distill_active_rate": 0.0,
                                    "actor/opsd_student_logprob_mean": self._masked_mean_item(
                                        student_outputs["log_probs"], advantage_shaping_mask
                                    ),
                                    "actor/opsd_teacher_logprob_mean": self._masked_mean_item(
                                        teacher_outputs["log_probs"], advantage_shaping_mask
                                    ),
                                }
                            )
                        elif actor_objective == "direct_reverse_kl":
                            distill_token_loss = compute_sampled_reverse_kl_surrogate_token_loss(
                                student_outputs["log_probs"], teacher_outputs["log_probs"]
                            )
                            distill_loss = aggregate_token_loss(
                                distill_token_loss,
                                distill_mask,
                                loss_agg_mode=self.config.loss_agg_mode,
                                global_batch_info=distill_global_info,
                            )
                            micro_metrics.update(
                                {
                                    "actor/opsd_distill_active_rate": (
                                        (distill_mask.sum(dim=-1) > 0).float().mean().item()
                                    ),
                                    "actor/opsd_distill_token_mean": self._masked_mean_item(
                                        distill_token_loss, distill_mask
                                    ),
                                    "actor/opsd_distill_token_max": self._masked_max_item(
                                        distill_token_loss, distill_mask
                                    ),
                                    "actor/opsd_reverse_kl_token_estimate_mean": self._masked_mean_item(
                                        reverse_kl_estimate, distill_mask
                                    ),
                                    "actor/opsd_reverse_kl_token_estimate_max": self._masked_max_item(
                                        reverse_kl_estimate, distill_mask
                                    ),
                                    "actor/opsd_student_logprob_mean": self._masked_mean_item(
                                        student_outputs["log_probs"], distill_mask
                                    ),
                                    "actor/opsd_teacher_logprob_mean": self._masked_mean_item(
                                        teacher_outputs["log_probs"], distill_mask
                                    ),
                                }
                            )
                        elif negative_kl_advantage_enabled:
                            teacher_evidence_scores = compute_negative_sampled_reverse_kl_advantages(
                                student_outputs["log_probs"],
                                teacher_outputs["log_probs"],
                            )
                            advantage_shaping_mask = distill_mask
                            policy_advantages = teacher_evidence_scores * distill_mask.to(
                                teacher_evidence_scores.dtype
                            )
                            micro_metrics.update(
                                {
                                    "actor/opsd_distill_active_rate": (
                                        (distill_mask.sum(dim=-1) > 0).float().mean().item()
                                    ),
                                    "actor/negative_kl_advantage_mean": self._masked_mean_item(
                                        policy_advantages, distill_mask
                                    ),
                                    "actor/negative_kl_advantage_abs_max": self._masked_max_item(
                                        policy_advantages.abs(), distill_mask
                                    ),
                                    "actor/opsd_student_logprob_mean": self._masked_mean_item(
                                        student_outputs["log_probs"], distill_mask
                                    ),
                                    "actor/opsd_teacher_logprob_mean": self._masked_mean_item(
                                        teacher_outputs["log_probs"], distill_mask
                                    ),
                                }
                            )
                        else:
                            raise RuntimeError(f"Unhandled OPSD actor objective: {actor_objective}")
                        micro_metrics.update(
                            {
                                "actor/opsd_response_reverse_kl_token_estimate_mean": self._masked_mean_item(
                                    reverse_kl_estimate, response_mask
                                ),
                                "actor/opsd_response_reverse_kl_token_estimate_max": self._masked_max_item(
                                    reverse_kl_estimate, response_mask
                                ),
                            }
                        )
                        micro_metrics.update(
                            self._valid_logprob_stats(
                                student_outputs["log_probs"],
                                response_mask,
                                "actor/opsd_student",
                            )
                        )

                    micro_metrics.update(
                        self._valid_logprob_stats(
                            teacher_outputs["log_probs"], response_mask, "actor/opsd_teacher"
                        )
                    )

                    teacher_sft_token_nll = None
                    teacher_sft_loss = None
                    if teacher_sft_enabled:
                        # The OPSD runtime requires generation temperature 1.0,
                        # so these are ordinary, untempered model log-probs.
                        teacher_sft_token_nll = -teacher_outputs["log_probs"]
                        teacher_sft_loss = aggregate_token_loss(
                            teacher_sft_token_nll,
                            teacher_sft_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                            global_batch_info=sft_global_info,
                        )
                        micro_metrics.update(
                            {
                                "actor/teacher_sft_success_rate": model_inputs[
                                    "opsd_teacher_sft_success"
                                ].float().mean().item(),
                                "actor/teacher_sft_active_rate": (
                                    (teacher_sft_mask.sum(dim=-1) > 0).float().mean().item()
                                ),
                                "actor/teacher_sft_token_nll_mean": self._masked_mean_item(
                                    teacher_sft_token_nll, teacher_sft_mask
                                ),
                                "actor/teacher_sft_token_nll_max": self._masked_max_item(
                                    teacher_sft_token_nll, teacher_sft_mask
                                ),
                                "actor/teacher_sft_target_tokens": teacher_sft_mask.sum().item(),
                            }
                        )

                    rlvr_loss = None
                    is_weights = None
                    if negative_kl_advantage_enabled and not rlvr_only_warmup and steering_signal_available:
                        self.config.global_batch_info.clear()
                        self.config.global_batch_info.update(distill_global_info)
                        student_rlvr_loss, student_rlvr_metrics = policy_loss_fn(
                            old_log_prob=model_inputs["student_behavior_log_probs"],
                            log_prob=student_outputs["log_probs"],
                            advantages=policy_advantages,
                            response_mask=distill_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                            config=self.config,
                            rollout_is_weights=None,
                        )
                        micro_metrics.update(
                            {
                                key.replace("actor/", "actor/student_negative_kl_"): value
                                for key, value in student_rlvr_metrics.items()
                            }
                        )
                    if mode == "opsd_rlvr":
                        if advantage_shaping_enabled and not rlvr_only_warmup:
                            self.config.global_batch_info.clear()
                            self.config.global_batch_info.update(rlvr_global_info)
                            student_rlvr_loss, student_rlvr_metrics = policy_loss_fn(
                                old_log_prob=model_inputs["student_behavior_log_probs"],
                                log_prob=student_outputs["log_probs"],
                                advantages=policy_advantages,
                                response_mask=response_mask,
                                loss_agg_mode=self.config.loss_agg_mode,
                                config=self.config,
                                rollout_is_weights=None,
                            )
                            micro_metrics.update(
                                {
                                    key.replace("actor/", "actor/student_"): value
                                    for key, value in student_rlvr_metrics.items()
                                }
                            )

                        teacher_rlvr_requested = (
                            not advantage_shaping_enabled
                            or float(opsd_config.get("rlvr_backward_scale", 0.0)) > 0.0
                        )
                        if teacher_rlvr_requested:
                            is_weights, is_metrics = compute_teacher_is_weights(
                                teacher_old_log_probs=model_inputs["teacher_old_log_probs"],
                                student_behavior_log_probs=model_inputs["student_behavior_log_probs"],
                                response_mask=model_inputs["response_attention_mask"],
                                mode=opsd_config["offpolicy_is_mode"],
                                clip=opsd_config["offpolicy_is_clip"],
                            )
                            micro_metrics.update(
                                {key.replace("opsd/", "actor/"): value for key, value in is_metrics.items()}
                            )
                            self.config.global_batch_info.clear()
                            self.config.global_batch_info.update(rlvr_global_info)
                            rlvr_loss, rlvr_metrics = policy_loss_fn(
                                old_log_prob=model_inputs["teacher_old_log_probs"],
                                log_prob=teacher_outputs["log_probs"],
                                advantages=model_inputs["advantages"],
                                response_mask=response_mask,
                                loss_agg_mode=self.config.loss_agg_mode,
                                config=self.config,
                                rollout_is_weights=is_weights,
                            )
                            micro_metrics.update(
                                {
                                    key.replace("actor/", "actor/teacher_"): value
                                    for key, value in rlvr_metrics.items()
                                }
                            )

                    one = response_mask.new_tensor(1.0)
                    distill_balance_scale = one
                    rlvr_balance_scale = one
                    if mode == "opsd_rlvr" and not rlvr_only_warmup and not advantage_shaping_enabled:
                        if teacher_model == "actor":
                            distill_balance_scale, rlvr_balance_scale, balance_metrics = resolve_branch_scales(
                                self.actor_module,
                                distill_loss,
                                rlvr_loss,
                                mix_weight=mix_weight,
                                balance_mode=opsd_config["balance_mode"],
                                balance_param_subset=opsd_config["balance_param_subset"],
                            )
                            micro_metrics.update(
                                {key.replace("opsd/", "actor/"): value for key, value in balance_metrics.items()}
                            )
                        elif opsd_config["balance_mode"] != "none":
                            raise ValueError("A separate OPSD teacher requires balance_mode=none.")

                    distill_weight = response_mask.new_tensor(0.0)
                    rlvr_weight = response_mask.new_tensor(0.0)
                    student_rlvr_weight = response_mask.new_tensor(0.0)
                    teacher_sft_weight = response_mask.new_tensor(
                        teacher_sft_weight_config if teacher_sft_enabled else 0.0
                    )
                    if negative_kl_advantage_enabled:
                        if not rlvr_only_warmup:
                            student_rlvr_weight = one * float(
                                opsd_config.get("distill_backward_scale", 1.0)
                            )
                    elif advantage_shaping_enabled:
                        if not rlvr_only_warmup:
                            student_rlvr_weight = one * float(
                                advantage_shaping_config.get("student_rlvr_backward_scale", 1.0)
                            )
                        rlvr_weight = one * float(opsd_config.get("rlvr_backward_scale", 0.0))
                    elif mode == "opsd":
                        distill_weight = one * float(opsd_config.get("distill_backward_scale", 1.0))
                    elif rlvr_only_warmup:
                        rlvr_weight = one * float(opsd_config.get("rlvr_backward_scale", 1.0))
                    else:
                        distill_weight = (
                            (1.0 - mix_weight)
                            * distill_balance_scale
                            * float(opsd_config.get("distill_backward_scale", 1.0))
                        )
                        rlvr_weight = (
                            mix_weight
                            * rlvr_balance_scale
                            * float(opsd_config.get("rlvr_backward_scale", 1.0))
                        )

                    micro_metrics.update(
                        {
                            "actor/opsd_distill_weight": distill_weight.detach().item(),
                            "actor/student_rlvr_weight": student_rlvr_weight.detach().item(),
                            "actor/teacher_rlvr_weight": rlvr_weight.detach().item(),
                            "actor/teacher_sft_weight": teacher_sft_weight.detach().item(),
                        }
                    )

                    if token_kl_logging_active and reverse_kl_estimate is not None:
                        remaining_samples = int(
                            token_kl_logging_config.get("max_samples_per_rank", 1)
                        ) - token_kl_samples_logged
                        if remaining_samples > 0:
                            token_kl_record, selected_samples = build_token_reverse_kl_log_record(
                                response_ids=model_inputs["responses"],
                                response_attention_mask=model_inputs["response_attention_mask"],
                                response_mask=response_mask,
                                distill_mask=distill_mask,
                                student_log_probs=student_outputs["log_probs"],
                                teacher_log_probs=teacher_outputs["log_probs"],
                                sample_indices=model_inputs["opsd_audit_sample_index"],
                                max_samples=remaining_samples,
                                max_tokens_per_sample=int(
                                    token_kl_logging_config.get("max_tokens_per_sample", 128)
                                ),
                                advantage_shaping_mask=advantage_shaping_mask,
                                advantages=model_inputs.get("advantages"),
                                shaped_advantages=(
                                    policy_advantages if advantage_shaping_enabled else None
                                ),
                                student_behavior_log_probs=model_inputs.get(
                                    "student_behavior_log_probs"
                                ),
                                policy_advantages=(
                                    policy_advantages
                                    if advantage_shaping_enabled or negative_kl_advantage_enabled
                                    else None
                                ),
                            )
                            token_kl_record.update(
                                {
                                    "record_type": "token_reverse_kl_microbatch",
                                    "global_step": global_steps,
                                    "optimizer_updates_completed_before_step": global_steps - 1,
                                    "rank": self._audit_rank(),
                                    "microbatch_index": audit_microbatch_index,
                                    "mode": mode,
                                    "actor_objective": actor_objective,
                                    "teacher_model": teacher_model,
                                    "teacher_conditioning": opsd_config.get("teacher_source"),
                                    "temperature": float(temperature),
                                    "pad_token_id": int(pad_token_id or 0),
                                    "advantage_shaping_enabled": advantage_shaping_enabled,
                                    "negative_kl_advantage_enabled": negative_kl_advantage_enabled,
                                    "distill_backward_scale": float(
                                        opsd_config.get("distill_backward_scale", 1.0)
                                    ),
                                }
                            )
                            append_jsonl(token_kl_ledger_path, token_kl_record)
                            token_kl_samples_logged += selected_samples
                            token_kl_tokens_logged += int(
                                token_kl_record["selected_token_count"]
                            )

                    audit_record = None
                    if audit_active and audit_config.get("full_batch_ledger", True):
                        audit_record = {
                            "record_type": "microbatch",
                            "global_step": global_steps,
                            "optimizer_updates_completed": global_steps - 1,
                            "trainer_updates_completed_before_step": global_steps - 1,
                            "rank": self._audit_rank(),
                            "microbatch_index": audit_microbatch_index,
                            "warmup_active": rlvr_only_warmup,
                            "actor_objective": actor_objective,
                            "temperature": float(temperature),
                            "teacher_model": teacher_model,
                            "teacher_prompt_identical_to_actor": bool(
                                torch.equal(model_inputs["teacher_input_ids"], model_inputs["input_ids"])
                                and torch.equal(
                                    model_inputs["teacher_attention_mask"], model_inputs["attention_mask"]
                                )
                                and torch.equal(
                                    model_inputs["teacher_position_ids"], model_inputs["position_ids"]
                                )
                            ),
                            "steering_conditioning": steering_conditioning,
                            "steering_config": steering_config if steering_conditioning else None,
                            "steering_audit": steering_audit_details if steering_conditioning else None,
                            "steering_apply_mask": steering_apply_mask,
                            "steering_source_indices": model_inputs.get("steering_source_indices"),
                            "steering_source_candidate_mask": model_inputs.get(
                                "steering_source_candidate_mask"
                            ),
                            "steering_source_signs": model_inputs.get("steering_source_signs"),
                            "steering_source_outcome_sign": model_inputs.get(
                                "steering_source_outcome_sign"
                            ),
                            "steering_source_response_mask": model_inputs.get(
                                "steering_source_response_mask"
                            ),
                            "actor_use_remove_padding": bool(self.use_remove_padding),
                            "teacher_use_remove_padding": bool(
                                self.teacher_use_remove_padding
                                if teacher_module is not self.actor_module
                                else self.use_remove_padding
                            ),
                            "loss_agg_mode": self.config.loss_agg_mode,
                            "sample_indices": model_inputs["opsd_audit_sample_index"],
                            "response_ids": model_inputs["responses"],
                            "response_attention_mask": model_inputs["response_attention_mask"],
                            "response_mask": response_mask,
                            "distill_mask": distill_mask,
                            "teacher_sft_mask": teacher_sft_mask,
                            "teacher_sft_success_values": model_inputs.get(
                                "opsd_teacher_sft_success_values"
                            ),
                            "teacher_sft_success": model_inputs.get("opsd_teacher_sft_success"),
                            "teacher_sft_think_end_exclusive": model_inputs.get(
                                "opsd_teacher_sft_think_end_exclusive"
                            ),
                            "actor_log_probs": None if student_outputs is None else student_outputs["log_probs"],
                            "teacher_log_probs": teacher_outputs["log_probs"],
                            "teacher_old_log_probs": model_inputs.get("teacher_old_log_probs"),
                            "student_behavior_log_probs": model_inputs.get("student_behavior_log_probs"),
                            "advantages": model_inputs.get("advantages"),
                            "advantages_shaped": (
                                policy_advantages
                                if (
                                    advantage_shaping_enabled or negative_kl_advantage_enabled
                                )
                                and not rlvr_only_warmup
                                else None
                            ),
                            "teacher_evidence_scores": teacher_evidence_scores,
                            "teacher_evidence_student_source": (
                                "recomputed_current_actor"
                                if teacher_evidence_scores is not None
                                else None
                            ),
                            "advantage_shaping_mask": advantage_shaping_mask,
                            "advantage_shaping_enabled": advantage_shaping_enabled,
                            "negative_kl_advantage_enabled": negative_kl_advantage_enabled,
                            "distill_token_surrogate": distill_token_loss,
                            "reverse_kl_token_estimate": reverse_kl_estimate,
                            "distill_loss_production": distill_loss,
                            "reverse_kl_estimate_production": reverse_kl_estimate_scalar,
                            "teacher_rlvr_loss_production": rlvr_loss,
                            "student_rlvr_loss_production": student_rlvr_loss,
                            "teacher_sft_token_nll": teacher_sft_token_nll,
                            "teacher_sft_loss_production": teacher_sft_loss,
                            "distill_weight": distill_weight,
                            "student_rlvr_weight": student_rlvr_weight,
                            "teacher_rlvr_weight": rlvr_weight,
                            "teacher_sft_weight": teacher_sft_weight,
                            "ppo_clip_ratio_low": (
                                self.config.clip_ratio
                                if self.config.clip_ratio_low is None
                                else self.config.clip_ratio_low
                            ),
                            "ppo_clip_ratio_high": (
                                self.config.clip_ratio
                                if self.config.clip_ratio_high is None
                                else self.config.clip_ratio_high
                            ),
                            "ppo_clip_ratio_c": self.config.get("clip_ratio_c", 3.0),
                            "teacher_is_upper_clip": opsd_config.get("offpolicy_is_clip"),
                            "teacher_is_mode": opsd_config.get("offpolicy_is_mode"),
                            "distill_global_info": distill_global_info,
                            "rlvr_global_info": rlvr_global_info,
                            "teacher_sft_global_info": sft_global_info,
                            "is_weights": is_weights,
                            "micro_metrics": micro_metrics,
                        }
                        if (
                            advantage_shaping_enabled or negative_kl_advantage_enabled
                        ) and not rlvr_only_warmup and student_rlvr_loss is not None:
                            audit_record["student_ppo_terms"] = ppo_token_terms(
                                old_log_prob=model_inputs["student_behavior_log_probs"],
                                log_prob=student_outputs["log_probs"],
                                advantages=policy_advantages,
                                is_weights=None,
                                clip_ratio_low=float(
                                    self.config.clip_ratio
                                    if self.config.clip_ratio_low is None
                                    else self.config.clip_ratio_low
                                ),
                                clip_ratio_high=float(
                                    self.config.clip_ratio
                                    if self.config.clip_ratio_high is None
                                    else self.config.clip_ratio_high
                                ),
                                clip_ratio_c=float(self.config.get("clip_ratio_c", 3.0)),
                            )
                            audit_record["student_ppo_response_mask"] = (
                                distill_mask if negative_kl_advantage_enabled else response_mask
                            )
                        if mode == "opsd_rlvr":
                            sampling_mask = model_inputs["response_attention_mask"]
                            raw_teacher_behavior_log_ratio = (
                                model_inputs["teacher_old_log_probs"]
                                - model_inputs["student_behavior_log_probs"]
                            )
                            audit_record["teacher_behavior_log_ratio"] = raw_teacher_behavior_log_ratio
                            audit_record["teacher_behavior_sequence_log_ratio"] = (
                                raw_teacher_behavior_log_ratio * sampling_mask
                            ).sum(dim=-1)
                            audit_record["teacher_ppo_terms"] = (
                                None
                                if rlvr_loss is None
                                else ppo_token_terms(
                                    old_log_prob=model_inputs["teacher_old_log_probs"],
                                    log_prob=teacher_outputs["log_probs"],
                                    advantages=model_inputs["advantages"],
                                    is_weights=is_weights,
                                    clip_ratio_low=float(
                                        self.config.clip_ratio
                                        if self.config.clip_ratio_low is None
                                        else self.config.clip_ratio_low
                                    ),
                                    clip_ratio_high=float(
                                        self.config.clip_ratio
                                        if self.config.clip_ratio_high is None
                                        else self.config.clip_ratio_high
                                    ),
                                    clip_ratio_c=float(self.config.get("clip_ratio_c", 3.0)),
                                )
                            )

                        if (
                            audit_config.get("reference_forward", True)
                            and audit_microbatch_index <= int(audit_config.get("reference_samples_per_rank", 1))
                        ):
                            references = {}
                            if student_outputs is not None:
                                references["actor"] = self._reference_forward_audit(
                                    model_inputs=model_inputs,
                                    production_log_probs=student_outputs["log_probs"],
                                    input_prefix="",
                                    module=self.actor_module,
                                    production_use_remove_padding=self.use_remove_padding,
                                    temperature=temperature,
                                    audit_config=audit_config,
                                )
                            references["teacher"] = self._reference_forward_audit(
                                model_inputs=model_inputs,
                                production_log_probs=teacher_outputs["log_probs"],
                                input_prefix="teacher_",
                                module=teacher_module,
                                production_use_remove_padding=(
                                    self.teacher_use_remove_padding
                                    if teacher_module is not self.actor_module
                                    else self.use_remove_padding
                                ),
                                temperature=temperature,
                                audit_config=audit_config,
                                steering_vectors=steering_vectors,
                                steering_scale=steering_scale,
                                steering_expected_total_layers=steering_config.get(
                                    "expected_total_layers"
                                ),
                                steering_expected_layer_indices=steering_config.get(
                                    "expected_layer_indices"
                                ),
                            )
                            for reference_name, reference in references.items():
                                if reference.get("status") != "PASS":
                                    audit_reference_failures.append(
                                        f"microbatch={audit_microbatch_index}:{reference_name}"
                                    )
                            audit_record["reference_forwards"] = references

                    total_loss_value = response_mask.new_tensor(0.0)
                    gradient_routing: dict[str, Any] = {}
                    if student_rlvr_loss is not None:
                        total_loss_value = (
                            total_loss_value
                            + student_rlvr_weight.detach() * student_rlvr_loss.detach()
                        )
                        if (
                            student_rlvr_weight.detach().item() != 0.0
                            and int(
                                (
                                    distill_global_info
                                    if negative_kl_advantage_enabled
                                    else rlvr_global_info
                                )["batch_num_tokens"]
                            )
                            > 0
                        ):
                            actor_gradient_audit = BranchGradientAudit(self.actor_module) if audit_active else None
                            teacher_gradient_audit = (
                                BranchGradientAudit(teacher_module)
                                if audit_active and teacher_model == "separate"
                                else None
                            )
                            self._backward_loss(
                                student_rlvr_weight * student_rlvr_loss * loss_scale_factor
                            )
                            actor_has_backward = True
                            if actor_gradient_audit is not None:
                                route_name = (
                                    "student_negative_kl_ppo_to_actor"
                                    if negative_kl_advantage_enabled
                                    else "student_shaped_rlvr_to_actor"
                                )
                                gradient_routing[route_name] = (
                                    actor_gradient_audit.close()
                                )
                            if teacher_gradient_audit is not None:
                                teacher_student_stats = teacher_gradient_audit.close()
                                teacher_route_name = (
                                    "student_negative_kl_ppo_to_teacher"
                                    if negative_kl_advantage_enabled
                                    else "student_shaped_rlvr_to_teacher"
                                )
                                gradient_routing[teacher_route_name] = teacher_student_stats
                                if teacher_student_stats["hook_calls"] != 0:
                                    raise RuntimeError(
                                        "Detached token advantages unexpectedly sent student PPO gradients "
                                        "to the separate teacher"
                                    )
                    if distill_loss is not None:
                        total_loss_value = total_loss_value + distill_weight.detach() * distill_loss.detach()
                        if (
                            distill_weight.detach().item() != 0.0
                            and int(distill_global_info["batch_num_tokens"]) > 0
                        ):
                            actor_gradient_audit = BranchGradientAudit(self.actor_module) if audit_active else None
                            teacher_gradient_audit = (
                                BranchGradientAudit(teacher_module)
                                if audit_active and teacher_model == "separate"
                                else None
                            )
                            self._backward_loss(distill_weight * distill_loss * loss_scale_factor)
                            actor_has_backward = True
                            if actor_gradient_audit is not None:
                                gradient_routing["distill_to_actor"] = actor_gradient_audit.close()
                            if teacher_gradient_audit is not None:
                                teacher_distill_stats = teacher_gradient_audit.close()
                                gradient_routing["distill_to_teacher"] = teacher_distill_stats
                                if teacher_distill_stats["hook_calls"] != 0:
                                    raise RuntimeError(
                                        "Separate teacher received gradients from detached reverse-KL distillation"
                                    )

                    teacher_objective_terms: list[torch.Tensor] = []
                    teacher_objective_components: list[str] = []
                    if rlvr_loss is not None:
                        total_loss_value = total_loss_value + rlvr_weight.detach() * rlvr_loss.detach()
                        if rlvr_weight.detach().item() != 0.0 and int(rlvr_global_info["batch_num_tokens"]) > 0:
                            teacher_objective_terms.append(rlvr_weight * rlvr_loss)
                            teacher_objective_components.append("rlvr")
                    if teacher_sft_loss is not None:
                        total_loss_value = (
                            total_loss_value + teacher_sft_weight.detach() * teacher_sft_loss.detach()
                        )
                        if (
                            teacher_sft_weight.detach().item() != 0.0
                            and int(sft_global_info["batch_num_tokens"]) > 0
                        ):
                            # Every DP rank must participate when any rank has
                            # SFT tokens. A locally empty mask still produces a
                            # graph-connected zero contribution; dropping that
                            # backward on just this rank can desynchronize FSDP
                            # collectives for sparse successful rollouts.
                            teacher_objective_terms.append(teacher_sft_weight * teacher_sft_loss)
                            teacher_objective_components.append("sft")

                    if teacher_objective_terms:
                        # RLVR and SFT share one teacher forward graph. Backward
                        # their exact weighted sum once, avoiding retain-graph
                        # behavior that is brittle under FSDP post-backward hooks.
                        teacher_objective = sum(teacher_objective_terms)
                        actor_gradient_audit = (
                            BranchGradientAudit(self.actor_module)
                            if audit_active and teacher_model == "separate"
                            else None
                        )
                        teacher_gradient_audit = BranchGradientAudit(teacher_module) if audit_active else None
                        self._backward_loss(teacher_objective * loss_scale_factor)
                        if teacher_model == "separate":
                            teacher_has_backward = True
                        else:
                            actor_has_backward = True
                        route_prefix = "teacher_joint" if teacher_sft_enabled else "teacher_rlvr"
                        gradient_routing["teacher_objective_components"] = teacher_objective_components
                        if audit_active:
                            local_rlvr_nonzero_advantage_tokens = 0
                            if rlvr_weight.detach().item() != 0.0 and model_inputs.get("advantages") is not None:
                                local_rlvr_nonzero_advantage_tokens = int(
                                    (
                                        (model_inputs["advantages"].detach().abs() > 0)
                                        & response_mask.detach().bool()
                                    )
                                    .sum()
                                    .item()
                                )
                            local_sft_tokens = 0
                            if teacher_sft_weight.detach().item() != 0.0 and teacher_sft_mask is not None:
                                local_sft_tokens = int(teacher_sft_mask.detach().sum().item())
                            # Global sparse-SFT aggregation intentionally adds a
                            # graph-connected zero term on locally empty ranks so
                            # every FSDP rank enters the same backward collective.
                            # Such a route has hooks/gradient tensors but a valid
                            # zero norm. Record the local mathematical support so
                            # offline verification can distinguish that case from
                            # a broken gradient route.
                            gradient_routing["teacher_local_objective_support"] = {
                                "rlvr_nonzero_advantage_tokens": local_rlvr_nonzero_advantage_tokens,
                                "sft_tokens": local_sft_tokens,
                                "expects_nonzero_gradient": bool(
                                    local_rlvr_nonzero_advantage_tokens or local_sft_tokens
                                ),
                            }
                        if actor_gradient_audit is not None:
                            actor_teacher_stats = actor_gradient_audit.close()
                            gradient_routing[f"{route_prefix}_to_actor"] = actor_teacher_stats
                            if actor_teacher_stats["hook_calls"] != 0:
                                raise RuntimeError(
                                    "Separate-teacher RLVR/SFT objective unexpectedly changed actor gradients"
                                )
                        if teacher_gradient_audit is not None:
                            gradient_routing[f"{route_prefix}_to_teacher"] = teacher_gradient_audit.close()

                    metrics["actor/opsd_loss"] += total_loss_value.item() * loss_scale_factor
                    if distill_loss is not None:
                        distill_value = distill_loss.detach().item() * loss_scale_factor
                        metrics["actor/opsd_distill_loss"] += distill_value
                        metrics["actor/opsd_reverse_kl_surrogate_loss"] += distill_value
                        metrics["actor/opsd_reverse_kl_loss"] += distill_value
                    if reverse_kl_estimate_scalar is not None:
                        metrics["actor/opsd_reverse_kl_estimate"] += (
                            reverse_kl_estimate_scalar.detach().item() * loss_scale_factor
                        )
                    if rlvr_loss is not None:
                        metrics["actor/teacher_rlvr_loss"] += rlvr_loss.detach().item() * loss_scale_factor
                    if student_rlvr_loss is not None:
                        student_loss_value = student_rlvr_loss.detach().item() * loss_scale_factor
                        metrics["actor/student_rlvr_loss"] += student_loss_value
                        if negative_kl_advantage_enabled:
                            metrics["actor/student_negative_kl_ppo_loss"] += student_loss_value
                    if teacher_sft_loss is not None:
                        metrics["actor/teacher_sft_loss"] += (
                            teacher_sft_loss.detach().item() * loss_scale_factor
                        )
                    append_to_dict(metrics, micro_metrics)

                    if audit_record is not None:
                        audit_record["gradient_routing"] = gradient_routing
                        audit_record["total_weighted_loss_production"] = total_loss_value
                        append_jsonl(audit_ledger_path, audit_record)

                    if debug_this_update and not debug_printed:
                        print(
                            "[OPSD DEBUG] "
                            f"step={global_steps} mode={mode} teacher_model={teacher_model} "
                            f"actor_objective={actor_objective} "
                            f"warmup={rlvr_only_warmup} total_loss={total_loss_value.item():.6e} "
                            f"distill_weight={distill_weight.item():.6e} "
                            f"student_rlvr_weight={student_rlvr_weight.item():.6e} "
                            f"teacher_rlvr_weight={rlvr_weight.item():.6e} "
                            f"teacher_sft_weight={teacher_sft_weight.item():.6e}"
                        )
                        debug_printed = True

                if actor_has_backward:
                    actor_step_attempted = True
                    actor_probe_before = parameter_probe(self.actor_module) if audit_active else None
                    actor_grad_norm = self._optimizer_step()
                    actor_did_step = bool(getattr(self, "_last_optimizer_step_succeeded", True))
                    actor_stepped_any = actor_stepped_any or actor_did_step
                    append_to_dict(metrics, {"actor/grad_norm": actor_grad_norm.detach().item()})
                if teacher_has_backward:
                    teacher_step_attempted = True
                    teacher_probe_before = parameter_probe(teacher_module) if audit_active else None
                    teacher_grad_norm, teacher_did_step = self._teacher_optimizer_step()
                    teacher_stepped_any = teacher_stepped_any or teacher_did_step
                    append_to_dict(metrics, {"actor/teacher_grad_norm": teacher_grad_norm.detach().item()})

                if audit_active:
                    append_jsonl(
                        audit_ledger_path,
                        {
                            "record_type": "optimizer_step",
                            "global_step": global_steps,
                            "optimizer_updates_completed_before_step": global_steps - 1,
                            "trainer_updates_completed_before_step": global_steps - 1,
                            "rank": self._audit_rank(),
                            "actor_objective": actor_objective,
                            "actor_attempted": actor_has_backward,
                            "actor_did_step": actor_did_step if actor_has_backward else False,
                            "actor_grad_norm": actor_grad_norm if actor_has_backward else None,
                            "actor_probe_before": actor_probe_before if actor_has_backward else None,
                            "actor_probe_after": parameter_probe(self.actor_module) if actor_has_backward else None,
                            "teacher_attempted": teacher_has_backward,
                            "teacher_did_step": teacher_did_step if teacher_has_backward else False,
                            "teacher_grad_norm": teacher_grad_norm if teacher_has_backward else None,
                            "teacher_probe_before": teacher_probe_before if teacher_has_backward else None,
                            "teacher_probe_after": parameter_probe(teacher_module) if teacher_has_backward else None,
                        },
                    )

        if gap_diagnostics_active:
            gathered_samples: list[list[dict[str, Any]] | None]
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                gathered_samples = [
                    None for _ in range(torch.distributed.get_world_size(group=dp_group))
                ]
                torch.distributed.all_gather_object(
                    gathered_samples, gap_local_samples, group=dp_group
                )
            else:
                gathered_samples = [gap_local_samples]
            global_gap_samples = [
                sample
                for rank_samples in gathered_samples
                if rank_samples is not None
                for sample in rank_samples
            ]
            gap_summary = summarize_sequence_gap_samples(global_gap_samples)
            metrics.update(
                {
                    f"actor/opsd_gap/{key}": value
                    for key, value in gap_summary.items()
                }
            )
            if self._audit_rank() == 0:
                append_jsonl(
                    gap_ledger_path,
                    {
                        "record_type": "sequence_gap_update_summary",
                        "global_step": global_steps,
                        "rank": self._audit_rank(),
                        "metrics": gap_summary,
                        "sample_count": len(global_gap_samples),
                        "prompt_tokens_logged": 0,
                        "masked_or_padded_response_tokens_logged": 0,
                        "crossfit_source_fold_for_target": (
                            None
                            if crossfit_steering_state is None
                            else crossfit_steering_state[
                                "source_fold_for_target"
                            ]
                        ),
                        "crossfit_global_fold_rollout_counts": (
                            None
                            if crossfit_steering_state is None
                            else crossfit_steering_state[
                                "global_fold_rollout_counts"
                            ]
                        ),
                        "crossfit_available": (
                            None
                            if crossfit_steering_state is None
                            else crossfit_steering_state["available"]
                        ),
                        "crossfit_vector_norms": (
                            None
                            if crossfit_steering_state is None
                            else crossfit_steering_state["vector_norms"]
                        ),
                        "steering_scale": steering_scale,
                        "steering_normalize": steering_config.get("normalize"),
                        "steering_layers": steering_config.get(
                            "expected_layer_indices"
                        ),
                        "diagnostic_only": True,
                        "gradient_route": "none",
                    },
                )
                print(
                    "[OPSD_GAP] "
                    f"step={global_steps} samples={len(global_gap_samples)} "
                    f"actor_gap={gap_summary.get('actor_gap', float('nan')):.9g} "
                    f"teacher_gap={gap_summary.get('teacher_gap', float('nan')):.9g} "
                    f"teacher_gap_lift={gap_summary.get('teacher_gap_lift', float('nan')):.9g} "
                    f"crossfit_gap_lift={gap_summary.get('crossfit_teacher_gap_lift', float('nan')):.9g} "
                    "prompt_tokens=0 padded_tokens=0 "
                    f"ledger={gap_ledger_path}"
                )

        self.actor_optimizer.zero_grad()
        if self.teacher_optimizer is not None:
            self.teacher_optimizer.zero_grad()
        if teacher_stepped_any and self.teacher_lr_scheduler is not None:
            teacher_lr = self.teacher_lr_scheduler.get_last_lr()[0]
            metrics["actor/teacher_lr"] = teacher_lr.item() if torch.is_tensor(teacher_lr) else teacher_lr
            self.teacher_lr_scheduler.step()

        # The worker uses this to avoid advancing the actor scheduler during an
        # independent-teacher-only warmup update.
        self._actor_optimizer_stepped = actor_stepped_any
        if token_kl_logging_active:
            append_jsonl(
                token_kl_ledger_path,
                {
                    "record_type": "token_reverse_kl_update_summary",
                    "global_step": global_steps,
                    "optimizer_updates_completed_before_step": global_steps - 1,
                    "rank": self._audit_rank(),
                    "actor_did_step": actor_stepped_any,
                    "teacher_did_step": teacher_stepped_any,
                    "warmup_active": rlvr_only_warmup,
                    "selected_sample_count": token_kl_samples_logged,
                    "selected_token_count": token_kl_tokens_logged,
                    "prompt_tokens_logged": 0,
                    "masked_or_padded_response_tokens_logged": 0,
                },
            )
            if self._audit_rank() == 0:
                print(
                    "[OPSD_TOKEN_REVERSE_KL] "
                    f"step={global_steps} samples={token_kl_samples_logged} "
                    f"tokens={token_kl_tokens_logged} prompt_tokens=0 padded_tokens=0 "
                    f"ledger={token_kl_ledger_path}"
                )
        if audit_active:
            audit_failed_tensor = torch.tensor(
                int(bool(audit_reference_failures)), dtype=torch.int32, device=get_device_id()
            )
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(
                    audit_failed_tensor, op=torch.distributed.ReduceOp.MAX, group=dp_group
                )
            audit_status = "FAIL" if audit_failed_tensor.item() else "PASS"
            global_audit_metrics = {
                "reverse_kl_estimate": self._audit_global_mean(
                    metrics["actor/opsd_reverse_kl_estimate"], dp_group=dp_group
                ),
                "reverse_kl_surrogate": self._audit_global_mean(
                    metrics["actor/opsd_reverse_kl_surrogate_loss"], dp_group=dp_group
                ),
                "teacher_rlvr_loss": self._audit_global_mean(
                    metrics["actor/teacher_rlvr_loss"], dp_group=dp_group
                ),
                "teacher_sft_loss": self._audit_global_mean(
                    metrics["actor/teacher_sft_loss"], dp_group=dp_group
                ),
                "student_rlvr_loss": self._audit_global_mean(
                    metrics["actor/student_rlvr_loss"], dp_group=dp_group
                ),
                "student_negative_kl_ppo_loss": self._audit_global_mean(
                    metrics["actor/student_negative_kl_ppo_loss"], dp_group=dp_group
                ),
                "teacher_sft_tokens": (
                    0 if sft_global_info is None else int(sft_global_info["batch_num_tokens"])
                ),
            }
            summary = {
                "record_type": "update_summary",
                "global_step": global_steps,
                "optimizer_updates_completed_before_step": global_steps - 1,
                "optimizer_updates_completed_after_step": global_steps,
                "trainer_updates_completed_before_step": global_steps - 1,
                "trainer_updates_completed_after_step": global_steps,
                "rank": self._audit_rank(),
                "warmup_active": rlvr_only_warmup,
                "actor_objective": actor_objective,
                "steering_signal_available": steering_signal_available,
                "advantage_shaping_enabled": advantage_shaping_enabled,
                "negative_kl_advantage_enabled": negative_kl_advantage_enabled,
                "teacher_sft_enabled": teacher_sft_enabled,
                "teacher_sft_target_scope": opsd_config.get("teacher_sft_target_scope"),
                "actor_step_attempted": actor_step_attempted,
                "actor_did_step": actor_stepped_any,
                "teacher_step_attempted": teacher_step_attempted,
                "teacher_did_step": teacher_stepped_any,
                "audit_status": audit_status,
                "local_reference_failures": audit_reference_failures,
                "actor_lr": self.actor_optimizer.param_groups[0]["lr"] if self.actor_optimizer is not None else None,
                "teacher_lr": (
                    self.teacher_optimizer.param_groups[0]["lr"] if self.teacher_optimizer is not None else None
                ),
                "metrics": metrics,
                "global_audit_metrics": global_audit_metrics,
            }
            append_jsonl(audit_ledger_path, summary)
            if self._audit_rank() == 0:
                print(
                    "[OPSD_AUDIT_VALUES] "
                    f"step={global_steps} status={audit_status} warmup={int(rlvr_only_warmup)} "
                    f"trainer_updates_completed_before_step={global_steps - 1} "
                    f"actor_did_step={int(actor_stepped_any)} teacher_did_step={int(teacher_stepped_any)} "
                    f"reverse_kl_estimate={global_audit_metrics['reverse_kl_estimate']:.9g} "
                    f"reverse_kl_surrogate={global_audit_metrics['reverse_kl_surrogate']:.9g} "
                    f"teacher_rlvr_loss={global_audit_metrics['teacher_rlvr_loss']:.9g} "
                    f"student_rlvr_loss={global_audit_metrics['student_rlvr_loss']:.9g} "
                    f"teacher_sft_loss={global_audit_metrics['teacher_sft_loss']:.9g} "
                    f"teacher_sft_tokens={global_audit_metrics['teacher_sft_tokens']} "
                    f"ledger={audit_ledger_path}"
                )
        return metrics
