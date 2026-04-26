import logging
import os
from contextlib import nullcontext

import torch

from recipe.opsd.opsd_loss import (
    aggregate_token_loss,
    build_sparse_topk_state,
    compute_full_generalized_divergence,
    compute_sampled_reverse_kl_surrogate_token_loss,
    compute_sampled_reverse_kl_token_estimate,
    compute_sparse_topk_alignment_metrics,
    compute_sparse_topk_tail_generalized_divergence,
    compute_teacher_is_weights,
    resolve_branch_scales,
    resolve_branch_scales_from_grad_norms,
    select_parameters_for_balance,
)
from verl import DataProto
from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.utils.device import get_device_id
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import logprobs_from_logits
from verl.workers.actor.dp_actor import DataParallelPPOActor

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class OPSDDataParallelPPOActor(DataParallelPPOActor):
    def __init__(self, config, actor_module, actor_optimizer=None, teacher_actor_module=None):
        super().__init__(config=config, actor_module=actor_module, actor_optimizer=actor_optimizer)
        self.teacher_actor_module = teacher_actor_module
        self._teacher_initialized = teacher_actor_module is None
        if self.teacher_actor_module is not None:
            self.teacher_actor_module.eval()
            for param in self.teacher_actor_module.parameters():
                param.requires_grad_(False)

    @staticmethod
    def _valid_logprob_stats(log_probs: torch.Tensor, response_mask: torch.Tensor, prefix: str) -> dict[str, float]:
        valid_log_probs = log_probs[response_mask.bool()]
        if valid_log_probs.numel() == 0:
            return {
                f"{prefix}_token_logprob_mean": float("nan"),
                f"{prefix}_token_logprob_std": float("nan"),
                f"{prefix}_seq_logprob_mean": float("nan"),
                f"{prefix}_seq_logprob_std": float("nan"),
            }

        valid_lengths = response_mask.sum(dim=-1).clamp_min(1)
        seq_mean = (log_probs * response_mask).sum(dim=-1) / valid_lengths
        return {
            f"{prefix}_token_logprob_mean": valid_log_probs.mean().item(),
            f"{prefix}_token_logprob_std": valid_log_probs.std(unbiased=False).item(),
            f"{prefix}_seq_logprob_mean": seq_mean.mean().item(),
            f"{prefix}_seq_logprob_std": seq_mean.std(unbiased=False).item(),
        }

    @staticmethod
    def _masked_mean_item(values: torch.Tensor, mask: torch.Tensor) -> float:
        denom = mask.sum()
        if denom.item() <= 0:
            return 0.0
        return ((values * mask).sum() / denom).item()

    @staticmethod
    def _masked_max_item(values: torch.Tensor, mask: torch.Tensor) -> float:
        valid_mask = mask.bool()
        if not valid_mask.any():
            return 0.0
        return values.masked_fill(~valid_mask, float("-inf")).max().item()

    def _use_ema_teacher(self, opsd_config: dict | None = None) -> bool:
        if self.teacher_actor_module is None:
            return False
        teacher_model = self.config.get("opsd_teacher_model", "actor")
        if opsd_config is not None:
            teacher_model = opsd_config.get("teacher_model", teacher_model)
            if opsd_config.get("mode", "opsd") != "opsd":
                return False
        return teacher_model == "ema"

    def _use_fixed_teacher(self, opsd_config: dict | None = None) -> bool:
        if self.teacher_actor_module is None:
            return False
        teacher_model = self.config.get("opsd_teacher_model", "actor")
        if opsd_config is not None:
            teacher_model = opsd_config.get("teacher_model", teacher_model)
            if opsd_config.get("mode", "opsd") != "opsd":
                return False
        return teacher_model == "fixed"

    def _use_distill_teacher_module(self, opsd_config: dict | None = None) -> bool:
        return self._use_ema_teacher(opsd_config) or self._use_fixed_teacher(opsd_config)

    @staticmethod
    def _named_tensor_map(module, *, include_buffers: bool = False) -> dict[str, torch.Tensor]:
        items = module.named_parameters()
        if include_buffers:
            items = module.named_buffers()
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
        if self.teacher_actor_module is None:
            return

        with torch.no_grad():
            actor_params = self._named_tensor_map(self.actor_module)
            teacher_params = self._named_tensor_map(self.teacher_actor_module)
            if actor_params.keys() != teacher_params.keys():
                raise RuntimeError("Actor and distillation teacher parameter sets do not match.")
            for name, teacher_param in teacher_params.items():
                self._update_tensor_like_(teacher_param, actor_params[name], ema_rate=ema_rate)

            actor_buffers = self._named_tensor_map(self.actor_module, include_buffers=True)
            teacher_buffers = self._named_tensor_map(self.teacher_actor_module, include_buffers=True)
            if actor_buffers.keys() != teacher_buffers.keys():
                raise RuntimeError("Actor and distillation teacher buffer sets do not match.")
            for name, teacher_buffer in teacher_buffers.items():
                self._update_tensor_like_(teacher_buffer, actor_buffers[name], ema_rate=None)

        self._teacher_initialized = True

    def _ensure_teacher_initialized(self, opsd_config: dict | None = None) -> None:
        if self._use_distill_teacher_module(opsd_config) and not self._teacher_initialized:
            self._sync_or_update_teacher_module(ema_rate=None)

    def mark_teacher_initialized(self) -> None:
        self._teacher_initialized = True

    def _get_distill_teacher_module(self, opsd_config: dict) -> torch.nn.Module:
        self._ensure_teacher_initialized(opsd_config)
        if self._use_distill_teacher_module(opsd_config):
            return self.teacher_actor_module
        return self.actor_module

    def _optimizer_step(self):
        grad_norm = super()._optimizer_step()
        if self._use_ema_teacher():
            if self.scaler is None and not torch.isfinite(grad_norm):
                return grad_norm
            self._sync_or_update_teacher_module(ema_rate=float(self.config.get("opsd_teacher_ema_rate", 0.05)))
        return grad_norm

    def _compute_selected_grad_norm(self, parameters: list[torch.nn.Parameter]) -> torch.Tensor:
        device = torch.device(self.device_name, get_device_id())
        norm_sq = torch.zeros((), device=device, dtype=torch.float32)
        scale = float(self.scaler.get_scale()) if self.scaler is not None else 1.0
        for param in parameters:
            if param.grad is None:
                continue
            grad = param.grad.detach().float()
            if scale != 1.0:
                grad = grad / scale
            norm_sq += grad.pow(2).sum()

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(norm_sq, op=torch.distributed.ReduceOp.SUM)
        return norm_sq.sqrt()

    def _backward_for_grad_norm(self, loss: torch.Tensor) -> None:
        self._backward_loss(loss)

    def _backward_loss(self, loss: torch.Tensor) -> None:
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def _measure_opsd_rlvr_branch_grad_norms(
        self,
        *,
        model_inputs: dict[str, torch.Tensor],
        response_mask: torch.Tensor,
        distill_mask: torch.Tensor,
        temperature: float,
        opsd_config: dict,
        policy_loss_fn,
        balance_params: list[torch.nn.Parameter],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distill_name = opsd_config.get("distill_loss", "topk_jsd")
        build_support_state = distill_name == "topk_jsd"
        return_full_log_probs = distill_name == "full_jsd"
        self.actor_optimizer.zero_grad()
        jsd_student_outputs = self._forward_opsd_branch(
            model_inputs,
            temperature=temperature,
            input_prefix="",
            topk=opsd_config["topk"] if build_support_state else None,
            return_full_log_probs=return_full_log_probs,
            track_grad=True,
        )
        jsd_teacher_outputs = self._forward_opsd_branch(
            model_inputs,
            temperature=temperature,
            input_prefix="teacher_",
            topk=opsd_config["topk"] if build_support_state else None,
            return_full_log_probs=return_full_log_probs,
            module=self._get_distill_teacher_module(opsd_config),
            track_grad=False,
            detach_support_state=True,
        )
        if distill_name == "sampled_reverse_kl":
            jsd_token_loss = compute_sampled_reverse_kl_surrogate_token_loss(
                jsd_student_outputs["log_probs"],
                jsd_teacher_outputs["log_probs"],
            )
        else:
            jsd_token_loss, _ = self._compute_distill_token_loss_and_metrics(
                distill_name=distill_name,
                student_outputs=jsd_student_outputs,
                teacher_outputs=jsd_teacher_outputs,
                distill_mask=distill_mask,
                distill_beta=float(opsd_config.get("distill_beta", 0.5)),
                distill_token_clip=opsd_config.get("distill_token_clip"),
                distill_token_clip_tail=bool(opsd_config.get("distill_token_clip_tail", True)),
            )
        jsd_loss = aggregate_token_loss(
            jsd_token_loss,
            distill_mask,
            loss_agg_mode=self.config.loss_agg_mode,
            global_batch_info=self.config.global_batch_info,
        )
        self._backward_for_grad_norm(jsd_loss)
        jsd_grad_norm = self._compute_selected_grad_norm(balance_params)
        self.actor_optimizer.zero_grad()

        teacher_outputs = self._forward_opsd_branch(
            model_inputs,
            temperature=temperature,
            input_prefix="teacher_",
            topk=opsd_config["topk"] if build_support_state else None,
            track_grad=True,
            detach_support_state=True,
        )
        is_weights, _ = compute_teacher_is_weights(
            teacher_old_log_probs=model_inputs["teacher_old_log_probs"],
            student_behavior_log_probs=model_inputs["student_behavior_log_probs"],
            response_mask=response_mask,
            mode=opsd_config["offpolicy_is_mode"],
            clip=opsd_config["offpolicy_is_clip"],
        )
        rlvr_loss, _ = policy_loss_fn(
            old_log_prob=model_inputs["teacher_old_log_probs"],
            log_prob=teacher_outputs["log_probs"],
            advantages=model_inputs["advantages"],
            response_mask=response_mask,
            loss_agg_mode=self.config.loss_agg_mode,
            config=self.config,
            rollout_is_weights=is_weights,
        )
        self._backward_for_grad_norm(rlvr_loss)
        rlvr_grad_norm = self._compute_selected_grad_norm(balance_params)
        self.actor_optimizer.zero_grad()
        return jsd_grad_norm, rlvr_grad_norm

    def _should_debug_print(self, opsd_config: dict) -> bool:
        interval = int(opsd_config.get("debug_print_interval", 0) or 0)
        if interval <= 0:
            return False

        self._opsd_update_step = getattr(self, "_opsd_update_step", 0) + 1
        if self._opsd_update_step % interval != 0:
            return False

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return True

    def _print_opsd_debug(
        self,
        *,
        opsd_config: dict,
        mode: str,
        response_mask: torch.Tensor,
        distill_name: str,
        distill_token_loss: torch.Tensor,
        student_log_probs: torch.Tensor,
        teacher_log_probs: torch.Tensor,
        distill_loss: torch.Tensor,
        total_loss: torch.Tensor,
        rlvr_loss: torch.Tensor | None = None,
        jsd_grad_norm: float | None = None,
        rlvr_grad_norm: float | None = None,
        jsd_scale: float | None = None,
        rlvr_scale: float | None = None,
        is_weight_mean: float | None = None,
        is_weight_max: float | None = None,
        student_behavior_log_probs: torch.Tensor | None = None,
        teacher_old_log_probs: torch.Tensor | None = None,
        advantages: torch.Tensor | None = None,
        is_weights: torch.Tensor | None = None,
    ) -> None:
        valid_lengths = response_mask.sum(dim=-1)
        if valid_lengths.numel() == 0:
            return

        sample_index = int(torch.argmax(valid_lengths).item())
        valid_mask = response_mask[sample_index].bool()
        if not valid_mask.any():
            return

        debug_num_tokens = int(opsd_config.get("debug_num_tokens", 8) or 8)
        token_indices = valid_mask.nonzero(as_tuple=False).flatten()[:debug_num_tokens]

        distill_values = distill_token_loss[sample_index, token_indices].detach().float().cpu().tolist()
        student_values = student_log_probs[sample_index, token_indices].detach().float().cpu().tolist()
        teacher_values = teacher_log_probs[sample_index, token_indices].detach().float().cpu().tolist()

        mask_sum = response_mask.sum().clamp_min(1)
        distill_mean = ((distill_token_loss * response_mask).sum() / mask_sum).detach().item()
        distill_max = distill_token_loss.masked_fill(~response_mask.bool(), float("-inf")).max().detach().item()
        student_mean = ((student_log_probs * response_mask).sum() / mask_sum).detach().item()
        teacher_mean = ((teacher_log_probs * response_mask).sum() / mask_sum).detach().item()

        debug_fields = [
            "[OPSD DEBUG]",
            f"update={getattr(self, '_opsd_update_step', 0)}",
            f"mode={mode}",
            f"distill={distill_name}",
            f"total_loss={total_loss.detach().item():.6f}",
            f"distill_loss={distill_loss.detach().item():.6f}",
            f"distill_token_mean={distill_mean:.6f}",
            f"distill_token_max={distill_max:.6f}",
            f"student_logprob_mean={student_mean:.6f}",
            f"teacher_logprob_mean={teacher_mean:.6f}",
        ]
        if rlvr_loss is not None:
            debug_fields.append(f"teacher_rlvr_loss={rlvr_loss.detach().item():.6e}")
        if jsd_grad_norm is not None:
            debug_fields.append(f"jsd_grad_norm={jsd_grad_norm:.6e}")
        if rlvr_grad_norm is not None:
            debug_fields.append(f"rlvr_grad_norm={rlvr_grad_norm:.6e}")
        if jsd_scale is not None:
            debug_fields.append(f"jsd_scale={jsd_scale:.6e}")
        if rlvr_scale is not None:
            debug_fields.append(f"rlvr_scale={rlvr_scale:.6e}")
        if is_weight_mean is not None:
            debug_fields.append(f"is_weight_mean={is_weight_mean:.6e}")
        if is_weight_max is not None:
            debug_fields.append(f"is_weight_max={is_weight_max:.6e}")

        if student_behavior_log_probs is not None:
            student_behavior_mean = ((student_behavior_log_probs * response_mask).sum() / mask_sum).detach().item()
            student_old_current_max_abs = (
                ((student_log_probs - student_behavior_log_probs).abs() * response_mask).max().detach().item()
            )
            debug_fields.append(f"student_behavior_logprob_mean={student_behavior_mean:.6f}")
            debug_fields.append(f"student_old_current_max_abs_diff={student_old_current_max_abs:.6e}")

        if teacher_old_log_probs is not None:
            teacher_old_mean = ((teacher_old_log_probs * response_mask).sum() / mask_sum).detach().item()
            teacher_old_current_max_abs = (
                ((teacher_log_probs - teacher_old_log_probs).abs() * response_mask).max().detach().item()
            )
            debug_fields.append(f"teacher_old_logprob_mean={teacher_old_mean:.6f}")
            debug_fields.append(f"teacher_old_current_max_abs_diff={teacher_old_current_max_abs:.6e}")

        if advantages is not None:
            masked_advantages = advantages[response_mask.bool()]
            if masked_advantages.numel() > 0:
                debug_fields.append(f"adv_mean={masked_advantages.mean().detach().item():.6f}")
                debug_fields.append(f"adv_std={masked_advantages.std(unbiased=False).detach().item():.6f}")
                debug_fields.append(f"adv_abs_max={masked_advantages.abs().max().detach().item():.6f}")
                debug_fields.append(
                    f"adv_nonzero_count={(masked_advantages.abs() > 1e-8).sum().detach().item()}"
                )

        if is_weights is not None:
            masked_is_weights = is_weights[response_mask.bool()]
            if masked_is_weights.numel() > 0:
                debug_fields.append(f"is_weight_min={masked_is_weights.min().detach().item():.6e}")
                debug_fields.append(f"is_weight_nonzero_count={(masked_is_weights > 0).sum().detach().item()}")
        print(" ".join(debug_fields))
        print(f"[OPSD DEBUG] sample_distill_tokens={distill_values}")
        print(f"[OPSD DEBUG] sample_student_logprobs={student_values}")
        print(f"[OPSD DEBUG] sample_teacher_logprobs={teacher_values}")

    def _forward_opsd_branch(
        self,
        micro_batch: dict[str, torch.Tensor],
        *,
        temperature: float,
        input_prefix: str,
        topk: int | None,
        return_full_log_probs: bool = False,
        module: torch.nn.Module | None = None,
        track_grad: bool = True,
        detach_support_state: bool = False,
    ) -> dict[str, torch.Tensor]:
        if "multi_modal_inputs" in micro_batch:
            raise NotImplementedError("OPSD does not support multi-modal inputs yet.")

        input_ids = micro_batch[f"{input_prefix}input_ids"]
        attention_mask = micro_batch[f"{input_prefix}attention_mask"]
        position_ids = micro_batch[f"{input_prefix}position_ids"]
        responses = micro_batch["responses"]
        response_length = responses.size(-1)
        module = self.actor_module if module is None else module

        if position_ids.dim() == 3:
            position_ids = position_ids.transpose(0, 1)

        grad_context = nullcontext() if track_grad else torch.no_grad()
        with grad_context:
            with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
                outputs = module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                logits = outputs.logits[:, -response_length - 1 : -1, :]
                logits = logits / temperature
                full_log_probs = None
                if return_full_log_probs:
                    full_log_probs = torch.log_softmax(logits, dim=-1)
                    log_probs = torch.gather(full_log_probs, dim=-1, index=responses.unsqueeze(-1)).squeeze(-1)
                else:
                    log_probs = logprobs_from_logits(logits, responses)
                sparse_state = {}
                if topk is not None:
                    support_source = logits.detach() if detach_support_state else logits
                    sparse_state = build_sparse_topk_state(support_source, topk=topk)
                del outputs
                del logits

        sparse_state["log_probs"] = log_probs
        if full_log_probs is not None:
            sparse_state["full_log_probs"] = full_log_probs
        return sparse_state

    def _compute_distill_token_loss_and_metrics(
        self,
        *,
        distill_name: str,
        student_outputs: dict[str, torch.Tensor],
        teacher_outputs: dict[str, torch.Tensor],
        distill_mask: torch.Tensor,
        distill_beta: float,
        distill_token_clip: float | None,
        distill_token_clip_tail: bool,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        micro_metrics: dict[str, float] = {}

        if distill_name == "topk_jsd":
            alignment_metrics = compute_sparse_topk_alignment_metrics(student_outputs, teacher_outputs)
            unclipped_distill_token_loss = compute_sparse_topk_tail_generalized_divergence(
                student_outputs,
                teacher_outputs,
                beta=distill_beta,
            )
            distill_token_loss = unclipped_distill_token_loss
            if distill_token_clip is not None:
                distill_token_loss = compute_sparse_topk_tail_generalized_divergence(
                    student_outputs,
                    teacher_outputs,
                    beta=distill_beta,
                    token_clip=distill_token_clip,
                    clip_tail=distill_token_clip_tail,
                )
            micro_metrics.update(
                {
                    "actor/opsd_top1_match_rate": (
                        (alignment_metrics["top1_match"] * distill_mask).sum().item() / distill_mask.sum().clamp_min(1).item()
                    ),
                    "actor/opsd_topk_jaccard_mean": (
                        (alignment_metrics["topk_jaccard"] * distill_mask).sum().item()
                        / distill_mask.sum().clamp_min(1).item()
                    ),
                    "actor/opsd_centered_logit_pearson_mean": (
                        (alignment_metrics["centered_logit_pearson"] * distill_mask).sum().item()
                        / distill_mask.sum().clamp_min(1).item()
                    ),
                    "actor/opsd_topk_divergence_beta": distill_beta,
                    "actor/opsd_topk_divergence_clip_tail": float(distill_token_clip_tail),
                    "actor/opsd_topk_divergence_token_mean": self._masked_mean_item(distill_token_loss, distill_mask),
                    "actor/opsd_topk_divergence_token_max": self._masked_max_item(distill_token_loss, distill_mask),
                    "actor/opsd_topk_divergence_unclipped_token_mean": self._masked_mean_item(
                        unclipped_distill_token_loss, distill_mask
                    ),
                    "actor/opsd_topk_divergence_unclipped_token_max": self._masked_max_item(
                        unclipped_distill_token_loss, distill_mask
                    ),
                    "actor/opsd_topk_divergence_clipfrac": self._masked_mean_item(
                        (distill_token_loss != unclipped_distill_token_loss).float(),
                        distill_mask,
                    ),
                }
            )
        elif distill_name == "full_jsd":
            unclipped_distill_token_loss = compute_full_generalized_divergence(
                student_outputs["full_log_probs"],
                teacher_outputs["full_log_probs"],
                beta=distill_beta,
                inputs_are_log_probs=True,
            )
            distill_token_loss = unclipped_distill_token_loss
            if distill_token_clip is not None:
                distill_token_loss = compute_full_generalized_divergence(
                    student_outputs["full_log_probs"],
                    teacher_outputs["full_log_probs"],
                    beta=distill_beta,
                    inputs_are_log_probs=True,
                    token_clip=distill_token_clip,
                )
            micro_metrics.update(
                {
                    "actor/opsd_full_divergence_beta": distill_beta,
                    "actor/opsd_full_divergence_token_mean": self._masked_mean_item(distill_token_loss, distill_mask),
                    "actor/opsd_full_divergence_token_max": self._masked_max_item(distill_token_loss, distill_mask),
                    "actor/opsd_full_divergence_unclipped_token_mean": self._masked_mean_item(
                        unclipped_distill_token_loss, distill_mask
                    ),
                    "actor/opsd_full_divergence_unclipped_token_max": self._masked_max_item(
                        unclipped_distill_token_loss, distill_mask
                    ),
                    "actor/opsd_full_divergence_clipfrac": self._masked_mean_item(
                        (distill_token_loss != unclipped_distill_token_loss).float(),
                        distill_mask,
                    ),
                }
            )
        elif distill_name == "sampled_reverse_kl":
            reverse_kl_estimate = compute_sampled_reverse_kl_token_estimate(
                student_outputs["log_probs"],
                teacher_outputs["log_probs"],
            )
            distill_token_loss = compute_sampled_reverse_kl_surrogate_token_loss(
                student_outputs["log_probs"],
                teacher_outputs["log_probs"],
            )
            micro_metrics.update(
                {
                    "actor/opsd_reverse_kl_token_estimate_mean": self._masked_mean_item(reverse_kl_estimate, distill_mask),
                    "actor/opsd_reverse_kl_token_estimate_max": self._masked_max_item(reverse_kl_estimate, distill_mask),
                }
            )
        else:
            raise ValueError(f"Unsupported opsd.distill_loss: {distill_name}")

        if distill_name in {"topk_jsd", "full_jsd"} and distill_beta == 0.5:
            micro_metrics.update(
                {
                    "actor/opsd_jsd_token_mean": self._masked_mean_item(distill_token_loss, distill_mask),
                    "actor/opsd_jsd_token_max": self._masked_max_item(distill_token_loss, distill_mask),
                }
            )
        return distill_token_loss, micro_metrics

    @GPUMemoryLogger(role="opsd dp actor", logger=logger)
    def update_policy(self, data: DataProto, dp_group=None, same_micro_num_in_dp: bool = True):
        opsd_config = data.meta_info.get("opsd_config")
        if not opsd_config or not opsd_config.get("enable", False):
            return super().update_policy(data, dp_group=dp_group, same_micro_num_in_dp=same_micro_num_in_dp)

        if self.config.use_dynamic_bsz:
            raise NotImplementedError("OPSD does not support actor.use_dynamic_bsz yet.")
        if self.config.use_kl_loss:
            raise NotImplementedError("OPSD does not support actor.use_kl_loss yet.")

        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        global_steps = int(data.meta_info.get("global_steps", 0) or 0)
        mode = opsd_config["mode"]
        mix_weight = opsd_config["mix_weight"]
        rlvr_warmup_steps = int(opsd_config.get("rlvr_warmup_steps", 0) or 0)
        rlvr_only_warmup = mode == "opsd_rlvr" and global_steps < rlvr_warmup_steps
        distill_name = opsd_config.get("distill_loss", "topk_jsd")
        build_support_state = distill_name == "topk_jsd"
        return_full_log_probs = distill_name == "full_jsd"
        distill_beta = float(opsd_config.get("distill_beta", 0.5))
        distill_token_clip = opsd_config.get("distill_token_clip")
        distill_token_clip_tail = bool(opsd_config.get("distill_token_clip_tail", True))
        debug_this_update = self._should_debug_print(opsd_config)
        debug_printed = False

        select_keys = [
            "responses",
            "response_mask",
            "opsd_distill_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "teacher_input_ids",
            "teacher_attention_mask",
            "teacher_position_ids",
        ]
        if mode == "opsd_rlvr":
            select_keys.extend(["advantages", "teacher_old_log_probs", "student_behavior_log_probs"])

        data = data.select(batch_keys=select_keys)
        mini_batches = data.split(self.config.ppo_mini_batch_size)

        metrics: dict[str, float | list[float]] = {
            "actor/opsd_loss": 0.0,
            "actor/opsd_distill_loss": 0.0,
            "actor/opsd_jsd_loss": 0.0,
            "actor/opsd_topk_divergence_loss": 0.0,
            "actor/opsd_full_divergence_loss": 0.0,
            "actor/opsd_reverse_kl_loss": 0.0,
            "actor/teacher_rlvr_loss": 0.0,
        }
        policy_loss_fn = get_policy_loss_fn(self.config.policy_loss.get("loss_mode", "vanilla"))

        for _ in range(self.config.ppo_epochs):
            for mini_batch in mini_batches:
                self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for micro_batch in micro_batches:
                    micro_batch = micro_batch.to(get_device_id())
                    model_inputs = dict(micro_batch.batch)
                    response_mask = model_inputs["response_mask"]
                    distill_mask = model_inputs["opsd_distill_mask"]
                    micro_metrics = {}
                    distill_balance_scale = None
                    rlvr_balance_scale = None
                    distill_loss = None
                    distill_weight = response_mask.new_tensor(0.0)
                    micro_metrics["actor/rlvr_warmup_active"] = float(rlvr_only_warmup)

                    if (
                        mode == "opsd_rlvr"
                        and not rlvr_only_warmup
                        and opsd_config["balance_mode"] == "grad_norm"
                        and mix_weight not in (0.0, 1.0)
                    ):
                        balance_params = select_parameters_for_balance(
                            self.actor_module, opsd_config["balance_param_subset"]
                        )
                        jsd_grad_norm, rlvr_grad_norm = self._measure_opsd_rlvr_branch_grad_norms(
                            model_inputs=model_inputs,
                            response_mask=response_mask,
                            distill_mask=distill_mask,
                            temperature=temperature,
                            opsd_config=opsd_config,
                            policy_loss_fn=policy_loss_fn,
                            balance_params=balance_params,
                        )
                        distill_balance_scale, rlvr_balance_scale, balance_metrics = resolve_branch_scales_from_grad_norms(
                            mix_weight=mix_weight,
                            jsd_grad_norm=jsd_grad_norm,
                            rlvr_grad_norm=rlvr_grad_norm,
                        )
                        micro_metrics.update({key.replace("opsd/", "actor/"): value for key, value in balance_metrics.items()})

                    separate_branch_backward = mode == "opsd_rlvr" and opsd_config.get("separate_backward", True)
                    if separate_branch_backward:
                        teacher_old_log_probs = model_inputs["teacher_old_log_probs"]
                        student_behavior_log_probs = model_inputs["student_behavior_log_probs"]
                        advantages = model_inputs["advantages"]

                        if rlvr_only_warmup:
                            rlvr_balance_scale = response_mask.new_tensor(1.0)
                        elif distill_balance_scale is None or rlvr_balance_scale is None:
                            if opsd_config["balance_mode"] == "none" or mix_weight in (0.0, 1.0):
                                one = response_mask.new_tensor(1.0)
                                distill_balance_scale = one
                                rlvr_balance_scale = one
                            else:
                                raise RuntimeError(
                                    "Branch scales must be resolved before separate OPSD+RLVR backward "
                                    f"when balance_mode={opsd_config['balance_mode']} and mix_weight={mix_weight}"
                                )

                        total_loss = response_mask.new_tensor(0.0)
                        rlvr_weight = response_mask.new_tensor(0.0)
                        distill_token_loss_debug = None
                        student_log_probs_debug = None
                        teacher_log_probs_debug = None

                        if not rlvr_only_warmup:
                            student_outputs = self._forward_opsd_branch(
                                model_inputs,
                                temperature=temperature,
                                input_prefix="",
                                topk=opsd_config["topk"] if build_support_state else None,
                                return_full_log_probs=return_full_log_probs,
                                track_grad=True,
                            )
                            teacher_distill_outputs = self._forward_opsd_branch(
                                model_inputs,
                                temperature=temperature,
                                input_prefix="teacher_",
                                topk=opsd_config["topk"] if build_support_state else None,
                                return_full_log_probs=return_full_log_probs,
                                module=self._get_distill_teacher_module(opsd_config),
                                track_grad=False,
                                detach_support_state=True,
                            )
                            distill_token_loss, distill_metrics = self._compute_distill_token_loss_and_metrics(
                                distill_name=distill_name,
                                student_outputs=student_outputs,
                                teacher_outputs=teacher_distill_outputs,
                                distill_mask=distill_mask,
                                distill_beta=distill_beta,
                                distill_token_clip=distill_token_clip,
                                distill_token_clip_tail=distill_token_clip_tail,
                            )
                            micro_metrics.update(distill_metrics)

                            distill_loss = aggregate_token_loss(
                                distill_token_loss,
                                distill_mask,
                                loss_agg_mode=self.config.loss_agg_mode,
                                global_batch_info=self.config.global_batch_info,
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
                                    "actor/opsd_student_logprob_mean": self._masked_mean_item(
                                        student_outputs["log_probs"], distill_mask
                                    ),
                                    "actor/opsd_teacher_logprob_mean": self._masked_mean_item(
                                        teacher_distill_outputs["log_probs"], distill_mask
                                    ),
                                    "actor/opsd_teacher_minus_student_logprob_mean": self._masked_mean_item(
                                        teacher_distill_outputs["log_probs"] - student_outputs["log_probs"],
                                        distill_mask,
                                    ),
                                }
                            )
                            micro_metrics.update(
                                self._valid_logprob_stats(student_outputs["log_probs"], distill_mask, "actor/opsd_student")
                            )
                            micro_metrics.update(
                                self._valid_logprob_stats(
                                    teacher_distill_outputs["log_probs"], distill_mask, "actor/opsd_teacher"
                                )
                            )
                            micro_metrics.update(
                                self._valid_logprob_stats(
                                    teacher_distill_outputs["log_probs"] - student_outputs["log_probs"],
                                    distill_mask,
                                    "actor/opsd_delta",
                                )
                            )

                            distill_backward_scale = distill_loss.new_tensor(opsd_config.get("distill_backward_scale", 1.0))
                            distill_weight = (1.0 - mix_weight) * distill_balance_scale * distill_backward_scale
                            micro_metrics.update(
                                {
                                    "actor/opsd_distill_backward_scale": distill_backward_scale.detach().item(),
                                    "actor/opsd_distill_weight": distill_weight.detach().item(),
                                }
                            )
                            total_loss = total_loss + distill_weight.detach() * distill_loss.detach()

                            if debug_this_update and not debug_printed:
                                distill_token_loss_debug = distill_token_loss.detach()
                                student_log_probs_debug = student_outputs["log_probs"].detach()
                                teacher_log_probs_debug = teacher_distill_outputs["log_probs"].detach()

                            if distill_weight.detach().item() != 0.0:
                                self._backward_loss((distill_weight * distill_loss) / self.gradient_accumulation)

                            del student_outputs
                            del teacher_distill_outputs
                            del distill_token_loss

                        is_weights, is_metrics = compute_teacher_is_weights(
                            teacher_old_log_probs=teacher_old_log_probs,
                            student_behavior_log_probs=student_behavior_log_probs,
                            response_mask=response_mask,
                            mode=opsd_config["offpolicy_is_mode"],
                            clip=opsd_config["offpolicy_is_clip"],
                        )
                        micro_metrics.update({key.replace("opsd/", "actor/"): value for key, value in is_metrics.items()})

                        teacher_outputs = self._forward_opsd_branch(
                            model_inputs,
                            temperature=temperature,
                            input_prefix="teacher_",
                            topk=None,
                            track_grad=True,
                            detach_support_state=True,
                        )
                        micro_metrics.update(
                            self._valid_logprob_stats(teacher_outputs["log_probs"], response_mask, "actor/opsd_teacher")
                        )
                        rlvr_loss, rlvr_metrics = policy_loss_fn(
                            old_log_prob=teacher_old_log_probs,
                            log_prob=teacher_outputs["log_probs"],
                            advantages=advantages,
                            response_mask=response_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                            config=self.config,
                            rollout_is_weights=is_weights,
                        )
                        micro_metrics.update(
                            {key.replace("actor/", "actor/teacher_"): value for key, value in rlvr_metrics.items()}
                        )

                        rlvr_backward_scale = rlvr_loss.new_tensor(opsd_config.get("rlvr_backward_scale", 1.0))
                        if rlvr_only_warmup:
                            rlvr_weight = rlvr_balance_scale * rlvr_backward_scale
                            micro_metrics.update(
                                {
                                    "actor/opsd_distill_weight": 0.0,
                                    "actor/teacher_rlvr_backward_scale": rlvr_backward_scale.detach().item(),
                                    "actor/teacher_rlvr_weight": rlvr_weight.detach().item(),
                                }
                            )
                        else:
                            rlvr_weight = mix_weight * rlvr_balance_scale * rlvr_backward_scale
                            micro_metrics.update(
                                {
                                    "actor/teacher_rlvr_backward_scale": rlvr_backward_scale.detach().item(),
                                    "actor/teacher_rlvr_weight": rlvr_weight.detach().item(),
                                }
                            )

                        total_loss = total_loss + rlvr_weight.detach() * rlvr_loss.detach()

                        if debug_this_update and not debug_printed and not rlvr_only_warmup:
                            is_weight_mean = micro_metrics.get("actor/is_weight_mean")
                            is_weight_max = micro_metrics.get("actor/is_weight_max")
                            jsd_grad_norm_debug = micro_metrics.get("actor/jsd_grad_norm")
                            rlvr_grad_norm_debug = micro_metrics.get("actor/rlvr_grad_norm")
                            jsd_scale_debug = micro_metrics.get("actor/jsd_scale")
                            rlvr_scale_debug = micro_metrics.get("actor/rlvr_scale")
                            self._print_opsd_debug(
                                opsd_config=opsd_config,
                                mode=mode,
                                response_mask=distill_mask,
                                distill_name=distill_name,
                                distill_token_loss=distill_token_loss_debug,
                                student_log_probs=student_log_probs_debug,
                                teacher_log_probs=teacher_log_probs_debug,
                                distill_loss=distill_loss.detach(),
                                total_loss=total_loss,
                                rlvr_loss=rlvr_loss,
                                jsd_grad_norm=jsd_grad_norm_debug,
                                rlvr_grad_norm=rlvr_grad_norm_debug,
                                jsd_scale=jsd_scale_debug,
                                rlvr_scale=rlvr_scale_debug,
                                is_weight_mean=is_weight_mean,
                                is_weight_max=is_weight_max,
                                student_behavior_log_probs=student_behavior_log_probs,
                                teacher_old_log_probs=teacher_old_log_probs,
                                advantages=advantages,
                                is_weights=is_weights,
                            )
                            debug_printed = True

                        if rlvr_weight.detach().item() != 0.0:
                            self._backward_loss((rlvr_weight * rlvr_loss) / self.gradient_accumulation)

                        metrics["actor/teacher_rlvr_loss"] += rlvr_loss.detach().item() / self.gradient_accumulation
                        metrics["actor/opsd_loss"] += total_loss.detach().item() / self.gradient_accumulation
                        if distill_loss is not None:
                            metrics["actor/opsd_distill_loss"] += distill_loss.detach().item() / self.gradient_accumulation
                            if distill_name == "topk_jsd":
                                metrics["actor/opsd_topk_divergence_loss"] += (
                                    distill_loss.detach().item() / self.gradient_accumulation
                                )
                            elif distill_name == "full_jsd":
                                metrics["actor/opsd_full_divergence_loss"] += (
                                    distill_loss.detach().item() / self.gradient_accumulation
                                )
                            elif distill_name == "sampled_reverse_kl":
                                metrics["actor/opsd_reverse_kl_loss"] += distill_loss.detach().item() / self.gradient_accumulation
                            if distill_name in {"topk_jsd", "full_jsd"} and distill_beta == 0.5:
                                metrics["actor/opsd_jsd_loss"] += (
                                    distill_loss.detach().item() / self.gradient_accumulation
                                )
                        append_to_dict(metrics, micro_metrics)
                        continue

                    student_outputs = None
                    if not rlvr_only_warmup:
                        student_outputs = self._forward_opsd_branch(
                            model_inputs,
                            temperature=temperature,
                            input_prefix="",
                            topk=opsd_config["topk"] if build_support_state else None,
                            return_full_log_probs=return_full_log_probs,
                            track_grad=True,
                        )
                    teacher_outputs = self._forward_opsd_branch(
                        model_inputs,
                        temperature=temperature,
                        input_prefix="teacher_",
                        topk=opsd_config["topk"] if build_support_state and not rlvr_only_warmup else None,
                        return_full_log_probs=return_full_log_probs and not rlvr_only_warmup,
                        module=self._get_distill_teacher_module(opsd_config),
                        track_grad=mode == "opsd_rlvr",
                        detach_support_state=mode == "opsd_rlvr",
                    )
                    if not rlvr_only_warmup:
                        distill_token_loss, distill_metrics = self._compute_distill_token_loss_and_metrics(
                            distill_name=distill_name,
                            student_outputs=student_outputs,
                            teacher_outputs=teacher_outputs,
                            distill_mask=distill_mask,
                            distill_beta=distill_beta,
                            distill_token_clip=distill_token_clip,
                            distill_token_clip_tail=distill_token_clip_tail,
                        )
                        micro_metrics.update(distill_metrics)

                        distill_loss = aggregate_token_loss(
                            distill_token_loss,
                            distill_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                            global_batch_info=self.config.global_batch_info,
                        )

                        micro_metrics.update(
                            {
                            "actor/opsd_distill_active_rate": (distill_mask.sum(dim=-1) > 0).float().mean().item(),
                            "actor/opsd_distill_token_mean": self._masked_mean_item(distill_token_loss, distill_mask),
                            "actor/opsd_distill_token_max": self._masked_max_item(distill_token_loss, distill_mask),
                            "actor/opsd_student_logprob_mean": self._masked_mean_item(
                                student_outputs["log_probs"], distill_mask
                            ),
                            "actor/opsd_teacher_logprob_mean": self._masked_mean_item(
                                teacher_outputs["log_probs"], distill_mask
                            ),
                            "actor/opsd_teacher_minus_student_logprob_mean": self._masked_mean_item(
                                teacher_outputs["log_probs"] - student_outputs["log_probs"],
                                distill_mask,
                            ),
                            }
                        )
                        micro_metrics.update(
                            self._valid_logprob_stats(student_outputs["log_probs"], distill_mask, "actor/opsd_student")
                        )
                    micro_metrics.update(
                        self._valid_logprob_stats(teacher_outputs["log_probs"], response_mask, "actor/opsd_teacher")
                    )
                    if not rlvr_only_warmup:
                        micro_metrics.update(
                            self._valid_logprob_stats(
                                teacher_outputs["log_probs"] - student_outputs["log_probs"],
                                distill_mask,
                                "actor/opsd_delta",
                            )
                        )

                    if mode == "opsd_rlvr":
                        teacher_old_log_probs = model_inputs["teacher_old_log_probs"]
                        student_behavior_log_probs = model_inputs["student_behavior_log_probs"]
                        advantages = model_inputs["advantages"]
                        is_weights, is_metrics = compute_teacher_is_weights(
                            teacher_old_log_probs=teacher_old_log_probs,
                            student_behavior_log_probs=student_behavior_log_probs,
                            response_mask=response_mask,
                            mode=opsd_config["offpolicy_is_mode"],
                            clip=opsd_config["offpolicy_is_clip"],
                        )
                        micro_metrics.update({key.replace("opsd/", "actor/"): value for key, value in is_metrics.items()})

                        rlvr_loss, rlvr_metrics = policy_loss_fn(
                            old_log_prob=teacher_old_log_probs,
                            log_prob=teacher_outputs["log_probs"],
                            advantages=advantages,
                            response_mask=response_mask,
                            loss_agg_mode=self.config.loss_agg_mode,
                            config=self.config,
                            rollout_is_weights=is_weights,
                        )
                        micro_metrics.update(
                            {key.replace("actor/", "actor/teacher_"): value for key, value in rlvr_metrics.items()}
                        )

                        if rlvr_only_warmup:
                            rlvr_balance_scale = rlvr_loss.new_tensor(1.0)
                        elif distill_balance_scale is None or rlvr_balance_scale is None:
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
                        rlvr_backward_scale = rlvr_loss.new_tensor(opsd_config.get("rlvr_backward_scale", 1.0))
                        if rlvr_only_warmup:
                            rlvr_weight = rlvr_balance_scale * rlvr_backward_scale
                            total_loss = rlvr_weight * rlvr_loss
                            micro_metrics.update(
                                {
                                    "actor/opsd_distill_weight": 0.0,
                                    "actor/teacher_rlvr_backward_scale": rlvr_backward_scale.detach().item(),
                                    "actor/teacher_rlvr_weight": rlvr_weight.detach().item(),
                                }
                            )
                        else:
                            distill_backward_scale = distill_loss.new_tensor(opsd_config.get("distill_backward_scale", 1.0))
                            distill_weight = (1.0 - mix_weight) * distill_balance_scale * distill_backward_scale
                            rlvr_weight = mix_weight * rlvr_balance_scale * rlvr_backward_scale
                            total_loss = distill_weight * distill_loss + rlvr_weight * rlvr_loss
                            micro_metrics.update(
                                {
                                    "actor/opsd_distill_backward_scale": distill_backward_scale.detach().item(),
                                    "actor/teacher_rlvr_backward_scale": rlvr_backward_scale.detach().item(),
                                    "actor/opsd_distill_weight": distill_weight.detach().item(),
                                    "actor/teacher_rlvr_weight": rlvr_weight.detach().item(),
                                }
                            )
                        metrics["actor/teacher_rlvr_loss"] += rlvr_loss.detach().item() / self.gradient_accumulation
                    else:
                        distill_backward_scale = distill_loss.new_tensor(opsd_config.get("distill_backward_scale", 1.0))
                        distill_weight = distill_backward_scale
                        micro_metrics.update(
                            {
                                "actor/opsd_distill_backward_scale": distill_backward_scale.detach().item(),
                                "actor/opsd_distill_weight": distill_weight.detach().item(),
                            }
                        )
                        total_loss = distill_weight * distill_loss

                    if debug_this_update and not debug_printed and not rlvr_only_warmup:
                        is_weight_mean = micro_metrics.get("actor/is_weight_mean")
                        is_weight_max = micro_metrics.get("actor/is_weight_max")
                        rlvr_debug_loss = rlvr_loss if mode == "opsd_rlvr" else None
                        teacher_old_debug = teacher_old_log_probs if mode == "opsd_rlvr" else None
                        student_behavior_debug = student_behavior_log_probs if mode == "opsd_rlvr" else None
                        advantages_debug = advantages if mode == "opsd_rlvr" else None
                        is_weights_debug = is_weights if mode == "opsd_rlvr" else None
                        jsd_grad_norm_debug = micro_metrics.get("actor/jsd_grad_norm")
                        rlvr_grad_norm_debug = micro_metrics.get("actor/rlvr_grad_norm")
                        jsd_scale_debug = micro_metrics.get("actor/jsd_scale")
                        rlvr_scale_debug = micro_metrics.get("actor/rlvr_scale")
                        self._print_opsd_debug(
                            opsd_config=opsd_config,
                            mode=mode,
                            response_mask=response_mask,
                            distill_name=distill_name,
                            distill_token_loss=distill_token_loss,
                            student_log_probs=student_outputs["log_probs"],
                            teacher_log_probs=teacher_outputs["log_probs"],
                            distill_loss=distill_loss,
                            total_loss=total_loss,
                            rlvr_loss=rlvr_debug_loss,
                            jsd_grad_norm=jsd_grad_norm_debug,
                            rlvr_grad_norm=rlvr_grad_norm_debug,
                            jsd_scale=jsd_scale_debug,
                            rlvr_scale=rlvr_scale_debug,
                            is_weight_mean=is_weight_mean,
                            is_weight_max=is_weight_max,
                            student_behavior_log_probs=student_behavior_debug,
                            teacher_old_log_probs=teacher_old_debug,
                            advantages=advantages_debug,
                            is_weights=is_weights_debug,
                        )
                        debug_printed = True

                    if mode == "opsd_rlvr" and opsd_config.get("separate_backward", True):
                        if distill_weight.detach().item() != 0.0:
                            self._backward_loss((distill_weight * distill_loss) / self.gradient_accumulation)
                        if rlvr_weight.detach().item() != 0.0:
                            self._backward_loss((rlvr_weight * rlvr_loss) / self.gradient_accumulation)
                    else:
                        self._backward_loss(total_loss / self.gradient_accumulation)

                    metrics["actor/opsd_loss"] += total_loss.detach().item() / self.gradient_accumulation
                    if distill_loss is not None:
                        metrics["actor/opsd_distill_loss"] += distill_loss.detach().item() / self.gradient_accumulation
                        if distill_name == "topk_jsd":
                            metrics["actor/opsd_topk_divergence_loss"] += (
                                distill_loss.detach().item() / self.gradient_accumulation
                            )
                        elif distill_name == "full_jsd":
                            metrics["actor/opsd_full_divergence_loss"] += (
                                distill_loss.detach().item() / self.gradient_accumulation
                            )
                        elif distill_name == "sampled_reverse_kl":
                            metrics["actor/opsd_reverse_kl_loss"] += distill_loss.detach().item() / self.gradient_accumulation
                        if distill_name in {"topk_jsd", "full_jsd"} and distill_beta == 0.5:
                            metrics["actor/opsd_jsd_loss"] += distill_loss.detach().item() / self.gradient_accumulation
                    append_to_dict(metrics, micro_metrics)

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        self.actor_optimizer.zero_grad()
        return metrics
