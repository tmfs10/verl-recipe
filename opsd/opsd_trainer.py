from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from recipe.opsd.audit import audit_is_enabled, validate_opsd_layout, write_json
from recipe.opsd.teacher_utils import (
    assign_prompt_crossfit_folds,
    build_teacher_sft_mask,
    select_sdpo_caa_source_indices,
    select_sdpo_teacher_candidate_indices,
    select_sdpo_teacher_indices,
)
from verl import DataProto
from verl.trainer.ppo.reward import compute_reward
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, compute_response_mask
from verl.utils.chat_template import apply_chat_template
from verl.utils.debug import marked_timer
from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import postprocess_data


class _ZeroRewardManager:
    def __call__(self, data: DataProto, return_dict: bool = False, **kwargs: Any):
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": {}}
        return reward_tensor


class _DiagnosticZeroRewardManager:
    def __init__(self, wrapped_reward_fn):
        self.wrapped_reward_fn = wrapped_reward_fn

    def __call__(self, data: DataProto, return_dict: bool = False, **kwargs: Any):
        reward_tensor, reward_extra_info = compute_reward(data, self.wrapped_reward_fn, **kwargs)
        verifier_reward = reward_tensor.sum(dim=-1).detach().cpu().tolist()

        if "acc" in reward_extra_info:
            correct = [float(x) for x in reward_extra_info["acc"]]
        else:
            correct = [float(x > 0) for x in verifier_reward]

        reward_extra_info = dict(reward_extra_info)
        reward_extra_info["opsd_verifier_reward"] = verifier_reward
        reward_extra_info["opsd_correct"] = correct

        zero_reward = torch.zeros_like(reward_tensor)
        if return_dict:
            return {"reward_tensor": zero_reward, "reward_extra_info": reward_extra_info}
        return zero_reward


class RayOPSDTrainer(RayPPOTrainer):
    def __init__(self, *args, reward_fn=None, val_reward_fn=None, teacher_tokenizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.teacher_tokenizer = teacher_tokenizer or self.tokenizer
        self.opsd_config = self.config.algorithm.opsd
        self.apply_chat_template_kwargs = dict(self.config.data.get("apply_chat_template_kwargs", {}))

        if self._opsd_get("teacher_model", "actor") == "separate":
            # RayPPOTrainer populates the actor optimizer horizon at runtime.
            # The independent teacher owns another scheduler and must receive
            # the identical horizon rather than retaining the config sentinel.
            with open_dict(self.config.actor_rollout_ref.opsd_teacher.optim):
                self.config.actor_rollout_ref.opsd_teacher.optim.total_training_steps = self.total_training_steps

        if OmegaConf.select(self.config, "reward_model.launch_reward_fn_async") is None:
            OmegaConf.set_struct(self.config, False)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "reward_model") is None:
                    self.config.reward_model = OmegaConf.create({})
                self.config.reward_model.launch_reward_fn_async = False
            OmegaConf.set_struct(self.config, True)

        if not self.opsd_config.enable:
            raise ValueError("recipe/opsd requires algorithm.opsd.enable=True")
        if self.config.algorithm.use_kl_in_reward or self.config.actor_rollout_ref.actor.use_kl_loss:
            raise NotImplementedError("OPSD does not support KL-in-reward or actor KL loss yet.")

    def _opsd_get(self, key: str, default: Any) -> Any:
        value = OmegaConf.select(self.config, f"algorithm.opsd.{key}")
        return default if value is None else value

    def _opsd_audit_config(self) -> dict[str, Any]:
        value = OmegaConf.select(self.config, "algorithm.opsd.audit")
        if value is None:
            return {"enabled": False}
        return OmegaConf.to_container(value, resolve=True)

    def _opsd_audit_output_dir(self, audit_config: dict[str, Any]) -> Path:
        configured = audit_config.get("output_dir")
        if configured:
            return Path(str(configured))
        return Path(str(self.config.trainer.default_local_dir)) / "opsd_audit"

    def _opsd_token_kl_logging_config(self) -> dict[str, Any]:
        value = OmegaConf.select(self.config, "algorithm.opsd.token_kl_logging")
        if value is None:
            return {"enabled": False}
        return OmegaConf.to_container(value, resolve=True)

    def _opsd_token_kl_output_dir(self, config: dict[str, Any]) -> Path:
        configured = config.get("output_dir")
        if configured:
            return Path(str(configured))
        return Path(str(self.config.trainer.default_local_dir)) / "opsd_token_kl"

    def _opsd_gap_diagnostics_config(self) -> dict[str, Any]:
        value = OmegaConf.select(
            self.config, "algorithm.opsd.steering.gap_diagnostics"
        )
        if value is None:
            return {"enabled": False}
        return OmegaConf.to_container(value, resolve=True)

    def _opsd_gap_output_dir(self, config: dict[str, Any]) -> Path:
        configured = config.get("output_dir")
        if configured:
            return Path(str(configured))
        return Path(str(self.config.trainer.default_local_dir)) / "opsd_gap"

    @staticmethod
    def _actor_layout_sha256(batch: DataProto) -> list[str]:
        """Hash each sample's exact actor token layout for the live audit.

        These hashes are captured before OPSD constructs any teacher fields and
        recomputed afterwards. They provide a compact, exact proof that the
        conditioning path did not append a solution, answer, or any other token
        to the actor layout; the existing bitwise actor/teacher equality check
        then proves the same for the steered teacher.
        """

        fields = ("input_ids", "attention_mask", "position_ids")
        batch_size = int(batch.batch.batch_size[0])
        hashes: list[str] = []
        for sample_index in range(batch_size):
            digest = hashlib.sha256()
            for field in fields:
                tensor = batch.batch[field][sample_index].detach().cpu().contiguous()
                digest.update(field.encode("utf-8"))
                digest.update(str(tensor.dtype).encode("utf-8"))
                digest.update(str(tuple(tensor.shape)).encode("utf-8"))
                digest.update(tensor.numpy().tobytes())
            hashes.append(digest.hexdigest())
        return hashes

    def fit(self):
        if self._opsd_get("mode", "opsd") != "opsd":
            return super().fit()

        original_reward_fn = self.reward_fn
        original_use_rm = self.use_rm
        self.reward_fn = (
            _DiagnosticZeroRewardManager(original_reward_fn) if original_reward_fn is not None else _ZeroRewardManager()
        )
        self.use_rm = False
        try:
            return super().fit()
        finally:
            self.reward_fn = original_reward_fn
            self.use_rm = original_use_rm

    def _get_student_behavior_log_probs(self, batch: DataProto) -> torch.Tensor:
        if "old_log_probs" in batch.batch:
            return batch.batch["old_log_probs"]
        if "rollout_log_probs" in batch.batch:
            return batch.batch["rollout_log_probs"]
        return self.actor_rollout_wg.compute_log_prob(batch).batch["old_log_probs"]

    def _compute_teacher_log_probs(self, teacher_logprob_batch: DataProto) -> torch.Tensor:
        teacher_model = self._opsd_get("teacher_model", "actor")
        if teacher_model in {"fixed", "ema", "separate"}:
            return self.actor_rollout_wg.compute_opsd_teacher_log_prob(teacher_logprob_batch).batch[
                "old_log_probs"
            ]
        return self.actor_rollout_wg.compute_log_prob(teacher_logprob_batch).batch["old_log_probs"]

    @staticmethod
    def _safe_corrcoef(x: np.ndarray, y: np.ndarray) -> float:
        if x.size < 2 or y.size < 2:
            return float("nan")
        if np.allclose(x, x[0]) or np.allclose(y, y[0]):
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    @staticmethod
    def _is_nontruncated_finish_reason(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, bytes):
            value = value.decode()
        value = str(value).strip().lower()
        return value not in {"length", "max_tokens", "max_new_tokens"}

    def _extract_correctness(self, batch: DataProto) -> np.ndarray | None:
        for key in ("opsd_correct", "acc", "reward"):
            if key in batch.non_tensor_batch:
                values = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
                if key == "reward":
                    values = (values > 0).astype(np.float32)
                return values

        if "token_level_scores" in batch.batch:
            return (batch.batch["token_level_scores"].sum(dim=-1).detach().cpu().numpy() > 0).astype(np.float32)
        return None

    def _compute_opsd_diagnostics(self, batch: DataProto) -> tuple[dict[str, list[float]], dict[str, float]] | None:
        if not self._opsd_get("log_diagnostics", False):
            return None

        response_mask = batch.batch.get("response_mask")
        if response_mask is None:
            response_mask = compute_response_mask(batch)
        response_mask = response_mask.float()
        lengths = response_mask.sum(dim=-1).clamp_min(1.0)

        if "teacher_old_log_probs" in batch.batch:
            teacher_log_probs = batch.batch["teacher_old_log_probs"]
        else:
            _, teacher_logprob_batch = self._build_teacher_conditioned_batch(batch)
            teacher_log_probs = self._compute_teacher_log_probs(teacher_logprob_batch)
        student_log_probs = self._get_student_behavior_log_probs(batch)

        teacher_mean = ((teacher_log_probs * response_mask).sum(dim=-1) / lengths).detach().cpu().numpy()
        student_mean = ((student_log_probs * response_mask).sum(dim=-1) / lengths).detach().cpu().numpy()
        delta = teacher_mean - student_mean
        teacher_better = (delta > 0).astype(np.float32)
        correct = self._extract_correctness(batch)
        finish_reasons = batch.non_tensor_batch.get("finish_reason")
        if finish_reasons is None:
            finish_reasons = batch.non_tensor_batch.get("stop_reason")
        nontruncated_mask = None
        if finish_reasons is not None:
            finish_reasons = np.asarray(finish_reasons, dtype=object)
            nontruncated_mask = np.array(
                [self._is_nontruncated_finish_reason(reason) for reason in finish_reasons],
                dtype=bool,
            )

        per_sample = {
            "opsd_teacher_logprob_mean": teacher_mean.tolist(),
            "opsd_student_logprob_mean": student_mean.tolist(),
            "opsd_teacher_minus_student": delta.tolist(),
            "opsd_teacher_better": teacher_better.tolist(),
        }
        if correct is not None:
            per_sample["opsd_correct"] = correct.tolist()
        if finish_reasons is not None:
            per_sample["finish_reason"] = finish_reasons.tolist()
        if nontruncated_mask is not None:
            per_sample["opsd_nontruncated"] = nontruncated_mask.astype(np.float32).tolist()

        metrics = {
            "opsd_teacher_logprob_mean": float(teacher_mean.mean()),
            "opsd_student_logprob_mean": float(student_mean.mean()),
            "opsd_teacher_minus_student_mean": float(delta.mean()),
            "opsd_teacher_better_rate": float(teacher_better.mean()),
        }

        if correct is not None:
            valid_mask = nontruncated_mask if nontruncated_mask is not None else np.ones_like(correct, dtype=bool)
            metrics["opsd_nontruncated_count"] = float(valid_mask.sum())
            if valid_mask.any():
                filtered_correct = correct[valid_mask]
                filtered_delta = delta[valid_mask]
                filtered_teacher_better = teacher_better[valid_mask]
                correct_mask = filtered_correct > 0.5
                incorrect_mask = ~correct_mask
                metrics["opsd_correct_rate"] = float(filtered_correct.mean())
                metrics["opsd_correct_vs_teacher_better_corr"] = self._safe_corrcoef(
                    filtered_correct, filtered_teacher_better
                )
                metrics["opsd_correct_vs_teacher_delta_corr"] = self._safe_corrcoef(filtered_correct, filtered_delta)
                if correct_mask.any():
                    metrics["opsd_teacher_delta_correct_mean"] = float(filtered_delta[correct_mask].mean())
                if incorrect_mask.any():
                    metrics["opsd_teacher_delta_incorrect_mean"] = float(filtered_delta[incorrect_mask].mean())
            else:
                metrics["opsd_correct_rate"] = float("nan")
                metrics["opsd_correct_vs_teacher_better_corr"] = float("nan")
                metrics["opsd_correct_vs_teacher_delta_corr"] = float("nan")

        return per_sample, metrics

    def _normalize_text_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if not isinstance(item, dict) or item.get("type") != "text":
                    raise NotImplementedError("OPSD text-only mode only supports plain-text chat content.")
                text_parts.append(item.get("text", ""))
            return "".join(text_parts)
        raise NotImplementedError(f"Unsupported chat content type for OPSD text-only mode: {type(content)}")

    def _get_ground_truth_answer(self, batch: DataProto, index: int) -> str:
        field = self._opsd_get("ground_truth_field", "ground_truth_answer")
        current: Any = batch.non_tensor_batch
        for part in field.split("."):
            if isinstance(current, dict):
                if part not in current:
                    raise KeyError(f"Missing OPSD ground-truth field '{field}' in non_tensor_batch.")
                current = current[part]
            elif isinstance(current, np.ndarray):
                current = current[index]
                if isinstance(current, dict):
                    if part not in current:
                        raise KeyError(f"Missing OPSD ground-truth field '{field}' in non_tensor_batch.")
                    current = current[part]
                else:
                    raise KeyError(f"Cannot traverse nested OPSD field '{field}' through non-dict value.")
            else:
                raise KeyError(f"Cannot traverse OPSD ground-truth field '{field}'.")
        if isinstance(current, np.ndarray):
            current = current[index]
        if current is None:
            raise ValueError(f"OPSD ground-truth field '{field}' is None for sample {index}.")
        return str(current)

    def _build_ground_truth_teacher_instruction(self, ground_truth_answer: str) -> str:
        teacher_prefix = self._opsd_get("teacher_prefix", "\n\nBelow is the ground truth answer:\n")
        teacher_suffix = self._opsd_get("teacher_suffix", "\n\nNow solve the problem")
        return f"{teacher_prefix}{ground_truth_answer}{teacher_suffix}"

    def _build_reference_solution_teacher_message(self, problem: str, ground_truth_answer: str) -> str:
        transition_prompt = (
            "\n\nAfter reading the reference solution above, make sure you truly understand "
            "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
            "own words and independent reasoning, derive the same final answer to the problem above. "
            "Think step by step, explore different approaches, and don't be afraid to backtrack "
            "or reconsider if something doesn't work out:\n"
        )
        return (
            f"Problem: {problem}\n\n"
            f"Here is a reference solution to this problem:\n"
            f"=== Reference Solution Begin ===\n{ground_truth_answer}\n=== Reference Solution End ===\n"
            f"{transition_prompt}\n"
            f"Please reason step by step, and put your final answer within \\boxed{{}}."
        )

    def _build_sdpo_teacher_instruction(self, successful_rollout: str) -> str:
        teacher_prefix = self._opsd_get(
            "sdpo_success_prefix",
            "\n\nBelow is a successful previous attempt for this question:\n",
        )
        teacher_suffix = self._opsd_get(
            "sdpo_success_suffix",
            "\n\nUse the successful previous attempt as implicit feedback and solve the problem again.",
        )
        return f"{teacher_prefix}{successful_rollout}{teacher_suffix}"

    def _build_teacher_messages(self, raw_prompt: Any, teacher_instruction: str | None) -> list[dict[str, Any]]:
        if not isinstance(raw_prompt, (list, np.ndarray)):
            raise TypeError(f"OPSD expects raw_prompt to be a list-like chat, got {type(raw_prompt)}")

        teacher_messages = []
        for message in list(raw_prompt):
            teacher_message = deepcopy(dict(message))
            if self._opsd_get("text_only", True):
                teacher_message["content"] = self._normalize_text_content(teacher_message.get("content", ""))
            teacher_messages.append(teacher_message)

        if teacher_instruction is None:
            return teacher_messages

        teacher_messages.append({"role": "user", "content": teacher_instruction})
        return teacher_messages

    def _get_problem_text(self, batch: DataProto, index: int) -> str:
        problem_values = batch.non_tensor_batch.get("problem", None)
        if problem_values is None:
            raise KeyError(
                "OPSD teacher_prompt_style=reference_solution_single_user requires a `problem` field in non_tensor_batch."
            )
        problem = problem_values[index]
        if problem is None:
            raise ValueError(f"OPSD problem field is None for sample {index}.")
        return str(problem)

    def _get_teacher_apply_chat_template_kwargs(self) -> dict[str, Any]:
        apply_kwargs = dict(self.apply_chat_template_kwargs)
        teacher_kwargs = self._opsd_get("teacher_apply_chat_template_kwargs", {}) or {}
        apply_kwargs.update(dict(teacher_kwargs))
        return apply_kwargs

    def _get_teacher_sft_think_end_token_ids(self) -> list[int]:
        think_end_tag = str(self._opsd_get("teacher_sft_think_end_tag", "</think>"))
        cache_key = (id(self.teacher_tokenizer), think_end_tag)
        if getattr(self, "_opsd_teacher_sft_think_end_cache_key", None) != cache_key:
            token_ids = self.teacher_tokenizer.encode(think_end_tag, add_special_tokens=False)
            if torch.is_tensor(token_ids):
                token_ids = token_ids.detach().cpu().tolist()
            token_ids = [int(token_id) for token_id in token_ids]
            if not token_ids:
                raise ValueError(
                    "algorithm.opsd.teacher_sft_think_end_tag tokenized to an empty sequence: "
                    f"{think_end_tag!r}"
                )
            self._opsd_teacher_sft_think_end_cache_key = cache_key
            self._opsd_teacher_sft_think_end_token_ids = token_ids
        return list(self._opsd_teacher_sft_think_end_token_ids)

    def _build_teacher_sft_fields(
        self,
        batch: DataProto,
        response_attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Build supervised targets for successful student rollouts."""

        sft_weight = float(self._opsd_get("teacher_sft_weight", 0.0) or 0.0)
        if sft_weight <= 0.0:
            return {}

        success_field = str(self._opsd_get("teacher_sft_success_field", "acc"))
        if success_field not in batch.non_tensor_batch:
            raise KeyError(
                "Teacher SFT requires its explicitly configured success field in non_tensor_batch: "
                f"{success_field!r}; available={sorted(batch.non_tensor_batch)}"
            )
        raw_values = np.asarray(batch.non_tensor_batch[success_field], dtype=np.float32)
        if raw_values.ndim != 1 or raw_values.shape[0] != batch.batch.batch_size[0]:
            raise ValueError(
                f"Teacher SFT success field {success_field!r} must contain one scalar per response, "
                f"got shape={raw_values.shape}"
            )
        if not np.isfinite(raw_values).all():
            raise ValueError(f"Teacher SFT success field {success_field!r} contains non-finite values")

        success_values = torch.as_tensor(
            raw_values,
            dtype=torch.float32,
            device=batch.batch["responses"].device,
        )
        success_threshold = float(self._opsd_get("teacher_sft_success_threshold", 0.5))
        success_mask = success_values > success_threshold
        think_end_token_ids = self._get_teacher_sft_think_end_token_ids()
        sft_mask, think_end_exclusive = build_teacher_sft_mask(
            batch.batch["responses"],
            response_attention_mask,
            success_mask,
            target_scope=str(self._opsd_get("teacher_sft_target_scope", "thinking_and_answer")),
            think_end_token_ids=think_end_token_ids,
        )
        return {
            "opsd_teacher_sft_mask": sft_mask,
            "opsd_teacher_sft_success_values": success_values,
            "opsd_teacher_sft_success": success_mask.to(torch.float32),
            "opsd_teacher_sft_think_end_exclusive": think_end_exclusive,
        }

    def _build_sdpo_teacher_instructions(
        self, batch: DataProto, response_mask: torch.Tensor
    ) -> tuple[list[str | None], torch.Tensor]:
        if "uid" not in batch.non_tensor_batch:
            raise KeyError("OPSD SDPO teacher mode requires uid in non_tensor_batch.")

        correct = self._extract_correctness(batch)
        if correct is None:
            raise ValueError("OPSD SDPO teacher mode requires per-sample correctness in the batch.")

        response_texts = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
        teacher_indices, distill_active = select_sdpo_teacher_indices(
            list(batch.non_tensor_batch["uid"].tolist()),
            [float(x) for x in correct.tolist()],
            distill_only_failed=bool(self._opsd_get("sdpo_distill_only_failed", True)),
            exclude_self_success=bool(self._opsd_get("sdpo_exclude_self_success", True)),
        )

        teacher_instructions: list[str | None] = []
        for teacher_idx in teacher_indices:
            if teacher_idx is None:
                teacher_instructions.append(None)
            else:
                teacher_instructions.append(self._build_sdpo_teacher_instruction(response_texts[teacher_idx]))

        distill_active_tensor = torch.as_tensor(
            distill_active, dtype=response_mask.dtype, device=response_mask.device
        ).unsqueeze(-1)
        distill_mask = response_mask * distill_active_tensor
        distill_mask = self._apply_distill_response_cap(distill_mask)
        return teacher_instructions, distill_mask

    def _build_sdpo_steering_fields(
        self, batch: DataProto, response_mask: torch.Tensor
    ) -> tuple[DataProto, DataProto]:
        """Build a ground-truth-free activation-steering batch.

        ``same_prompt`` retains the historical rectangular candidate layout.
        ``global_batch`` deliberately carries only one outcome sign per source
        rollout.  The actor worker either all-reduces CAA activation statistics
        or a verifier-weighted activation-probe gradient, avoiding an
        intractable targets-by-global-sources tensor in both cases.
        """

        if "uid" not in batch.non_tensor_batch:
            raise KeyError("OPSD SDPO steering mode requires uid in non_tensor_batch.")
        correct = self._extract_correctness(batch)
        if correct is None:
            raise ValueError("OPSD SDPO steering mode requires per-sample correctness in the batch.")

        steering_config = self._opsd_get("steering", {}) or {}
        source_mode = steering_config.get("source_mode", "caa")
        caa_scope = steering_config.get("caa_scope", "same_prompt")
        uids = list(batch.non_tensor_batch["uid"].tolist())
        correctness = [float(value) for value in correct.tolist()]
        if caa_scope not in {"same_prompt", "global_batch"}:
            raise ValueError(f"Unsupported opsd.steering.caa_scope: {caa_scope}")
        if caa_scope == "global_batch":
            if source_mode not in {"caa", "policy_gradient"}:
                raise ValueError(
                    "global_batch steering requires source_mode=caa or policy_gradient"
                )
            if bool(self._opsd_get("sdpo_distill_only_failed", False)):
                raise ValueError("global_batch CAA steering must remain outcome-symmetric")

            correct_tensor = torch.as_tensor(
                correct, dtype=torch.float32, device=response_mask.device
            )
            outcome_sign = torch.where(
                correct_tensor > 0.5,
                torch.ones_like(correct_tensor, dtype=response_mask.dtype),
                -torch.ones_like(correct_tensor, dtype=response_mask.dtype),
            )
            globally_mixed = bool((outcome_sign > 0).any() and (outcome_sign < 0).any())
            active = torch.full(
                (response_mask.size(0), 1),
                float(globally_mixed),
                dtype=response_mask.dtype,
                device=response_mask.device,
            )
            distill_mask = self._apply_distill_response_cap(response_mask * active)
            responses = batch.batch["responses"]
            response_length = responses.size(-1)
            response_attention_mask = batch.batch["attention_mask"][:, -response_length:]
            gap_config = steering_config.get("gap_diagnostics", {}) or {}
            gap_tensors: dict[str, torch.Tensor] = {}
            if bool(gap_config.get("enabled", False)):
                folds, prompt_groups, prompt_count = assign_prompt_crossfit_folds(
                    uids, seed=int(gap_config.get("fold_seed", 1234))
                )
                gap_tensors = {
                    "opsd_gap_crossfit_fold": torch.as_tensor(
                        folds, dtype=torch.int64, device=response_mask.device
                    ),
                    "opsd_gap_prompt_group": torch.as_tensor(
                        prompt_groups, dtype=torch.int64, device=response_mask.device
                    ),
                    "opsd_gap_prompt_count": torch.full(
                        (response_mask.size(0),),
                        prompt_count,
                        dtype=torch.int64,
                        device=response_mask.device,
                    ),
                }
            prefixed_teacher_fields = DataProto.from_dict(
                tensors={
                    "teacher_input_ids": batch.batch["input_ids"],
                    "teacher_attention_mask": batch.batch["attention_mask"],
                    "teacher_position_ids": batch.batch["position_ids"],
                    "response_attention_mask": response_attention_mask,
                    "opsd_distill_mask": distill_mask,
                    "steering_source_outcome_sign": outcome_sign,
                    **gap_tensors,
                }
            )
            teacher_logprob_batch = DataProto.from_dict(
                tensors={
                    "responses": responses,
                    "input_ids": batch.batch["input_ids"],
                    "attention_mask": batch.batch["attention_mask"],
                    "position_ids": batch.batch["position_ids"],
                }
            )
            return prefixed_teacher_fields, teacher_logprob_batch

        if source_mode == "caa":
            positive_indices, negative_indices, distill_active = select_sdpo_caa_source_indices(
                uids,
                correctness,
                distill_only_failed=bool(self._opsd_get("sdpo_distill_only_failed", False)),
            )
        elif source_mode == "positive":
            positive_indices, distill_active = select_sdpo_teacher_candidate_indices(
                uids,
                correctness,
                distill_only_failed=bool(self._opsd_get("sdpo_distill_only_failed", True)),
                exclude_self_success=bool(self._opsd_get("sdpo_exclude_self_success", True)),
                aggregation=steering_config.get("correct_rollout_aggregation", "all"),
            )
            negative_indices = [[] for _ in positive_indices]
        else:
            raise ValueError(f"Unsupported opsd.steering.source_mode: {source_mode}")

        batch_size = batch.batch.batch_size[0]
        source_indices = [
            positives + negatives
            for positives, negatives in zip(positive_indices, negative_indices)
        ]
        source_signs = [
            ([1.0] * len(positives)) + ([-1.0] * len(negatives))
            for positives, negatives in zip(positive_indices, negative_indices)
        ]
        max_candidates = max(1, max((len(indices) for indices in source_indices), default=0))

        def gather_source_tensor(key: str) -> torch.Tensor:
            source = batch.batch[key]
            rows = []
            for target_idx, indices in enumerate(source_indices):
                fallback_idx = indices[0] if indices else target_idx
                rows.append(
                    torch.stack(
                        [
                            source[indices[slot_idx] if slot_idx < len(indices) else fallback_idx]
                            for slot_idx in range(max_candidates)
                        ],
                        dim=0,
                    )
                )
            return torch.stack(rows, dim=0)

        source_input_ids = gather_source_tensor("input_ids")
        source_attention_mask = gather_source_tensor("attention_mask")
        source_position_ids = gather_source_tensor("position_ids")

        source_response_rows = []
        candidate_mask_rows = []
        source_sign_rows = []
        source_index_rows = []
        for target_idx, indices in enumerate(source_indices):
            response_rows = []
            candidate_mask = []
            sign_row = []
            index_row = []
            for slot_idx in range(max_candidates):
                has_candidate = slot_idx < len(indices)
                source_idx = indices[slot_idx] if has_candidate else target_idx
                response_rows.append(
                    response_mask[source_idx]
                    if has_candidate
                    else torch.zeros_like(response_mask[target_idx])
                )
                candidate_mask.append(float(has_candidate))
                sign_row.append(source_signs[target_idx][slot_idx] if has_candidate else 0.0)
                index_row.append(source_idx if has_candidate else -1)
            source_response_rows.append(torch.stack(response_rows, dim=0))
            candidate_mask_rows.append(
                torch.as_tensor(candidate_mask, dtype=response_mask.dtype, device=response_mask.device)
            )
            source_sign_rows.append(
                torch.as_tensor(sign_row, dtype=response_mask.dtype, device=response_mask.device)
            )
            source_index_rows.append(
                torch.as_tensor(index_row, dtype=torch.int64, device=response_mask.device)
            )

        source_response_mask = torch.stack(source_response_rows, dim=0)
        candidate_mask = torch.stack(candidate_mask_rows, dim=0)
        steering_source_signs = torch.stack(source_sign_rows, dim=0)
        steering_source_indices = torch.stack(source_index_rows, dim=0)
        distill_active_tensor = torch.as_tensor(
            distill_active, dtype=response_mask.dtype, device=response_mask.device
        ).unsqueeze(-1)
        distill_mask = self._apply_distill_response_cap(response_mask * distill_active_tensor)

        responses = batch.batch["responses"]
        response_length = responses.size(-1)
        response_attention_mask = batch.batch["attention_mask"][:, -response_length:]
        prefixed_teacher_fields = DataProto.from_dict(
            tensors={
                # Teacher and student token inputs are deliberately identical.
                # The detached hidden-state intervention is the only privileged signal.
                "teacher_input_ids": batch.batch["input_ids"],
                "teacher_attention_mask": batch.batch["attention_mask"],
                "teacher_position_ids": batch.batch["position_ids"],
                "response_attention_mask": response_attention_mask,
                "opsd_distill_mask": distill_mask,
                "steering_source_input_ids": source_input_ids,
                "steering_source_attention_mask": source_attention_mask,
                "steering_source_position_ids": source_position_ids,
                "steering_source_response_mask": source_response_mask,
                "steering_source_candidate_mask": candidate_mask,
                "steering_source_signs": steering_source_signs,
                "steering_source_indices": steering_source_indices,
            }
        )
        teacher_logprob_batch = DataProto.from_dict(
            tensors={
                "responses": responses,
                "input_ids": batch.batch["input_ids"],
                "attention_mask": batch.batch["attention_mask"],
                "position_ids": batch.batch["position_ids"],
            }
        )
        if not torch.equal(prefixed_teacher_fields.batch["teacher_input_ids"], batch.batch["input_ids"]):
            raise RuntimeError("Steering teacher inputs must be bitwise identical to actor inputs")
        if not torch.equal(
            prefixed_teacher_fields.batch["teacher_attention_mask"], batch.batch["attention_mask"]
        ):
            raise RuntimeError("Steering teacher attention masks must match actor attention masks")
        if not torch.equal(
            prefixed_teacher_fields.batch["teacher_position_ids"], batch.batch["position_ids"]
        ):
            raise RuntimeError("Steering teacher position IDs must match actor position IDs")
        return prefixed_teacher_fields, teacher_logprob_batch

    def _apply_distill_response_cap(self, distill_mask: torch.Tensor) -> torch.Tensor:
        max_distill_response_tokens = self._opsd_get("distill_max_response_tokens", None)
        if max_distill_response_tokens is None:
            return distill_mask

        max_distill_response_tokens = int(max_distill_response_tokens)
        capped_positions = (
            torch.arange(distill_mask.size(-1), device=distill_mask.device).unsqueeze(0)
            < max_distill_response_tokens
        )
        return distill_mask * capped_positions.to(distill_mask.dtype)

    def _build_teacher_conditioned_batch(self, batch: DataProto) -> tuple[DataProto, DataProto]:
        response_mask = batch.batch.get("response_mask")
        if response_mask is None:
            response_mask = compute_response_mask(batch)
        response_mask = response_mask.float()

        teacher_source = self._opsd_get("teacher_source", "ground_truth")
        sdpo_conditioning_mode = self._opsd_get("sdpo_conditioning_mode", "prompt_append")
        if teacher_source == "sdpo_success_rollout" and sdpo_conditioning_mode == "steering":
            return self._build_sdpo_steering_fields(batch, response_mask)

        if "raw_prompt" not in batch.non_tensor_batch:
            raise KeyError("OPSD requires data.return_raw_chat=True so raw_prompt is available in the batch.")

        opsd_max_prompt_length = OmegaConf.select(self.config, "algorithm.opsd.max_prompt_length")
        max_prompt_length = opsd_max_prompt_length or self.config.data.max_prompt_length
        opsd_truncation = OmegaConf.select(self.config, "algorithm.opsd.truncation")
        truncation = opsd_truncation or self.config.data.get("truncation", "error")
        pad_token_id = (
            self.teacher_tokenizer.pad_token_id
            if self.teacher_tokenizer.pad_token_id is not None
            else self.teacher_tokenizer.eos_token_id
        )

        teacher_prompt_style = self._opsd_get("teacher_prompt_style", "append_instruction")
        if teacher_source == "ground_truth":
            teacher_instructions = [
                self._get_ground_truth_answer(batch, index) for index in range(batch.batch.batch_size[0])
            ]
            distill_mask = self._apply_distill_response_cap(response_mask)
        elif teacher_source == "sdpo_success_rollout":
            teacher_instructions, distill_mask = self._build_sdpo_teacher_instructions(batch, response_mask)
        else:
            raise ValueError(f"Unsupported opsd.teacher_source: {teacher_source}")

        teacher_prompts = []
        teacher_prompt_masks = []
        teacher_apply_kwargs = self._get_teacher_apply_chat_template_kwargs()
        for index in range(batch.batch.batch_size[0]):
            if teacher_source == "ground_truth" and teacher_prompt_style == "reference_solution_single_user":
                teacher_messages = [
                    {
                        "role": "user",
                        "content": self._build_reference_solution_teacher_message(
                            self._get_problem_text(batch, index),
                            teacher_instructions[index],
                        ),
                    }
                ]
            elif teacher_source == "ground_truth":
                teacher_messages = self._build_teacher_messages(
                    batch.non_tensor_batch["raw_prompt"][index],
                    self._build_ground_truth_teacher_instruction(teacher_instructions[index]),
                )
            else:
                teacher_messages = self._build_teacher_messages(
                    batch.non_tensor_batch["raw_prompt"][index], teacher_instructions[index]
                )
            teacher_prompt = apply_chat_template(
                self.teacher_tokenizer,
                teacher_messages,
                tokenize=False,
                add_generation_prompt=True,
                **teacher_apply_kwargs,
            )
            prompt_inputs = self.teacher_tokenizer(teacher_prompt, return_tensors="pt", add_special_tokens=False)
            prompt_ids, prompt_attention_mask = postprocess_data(
                input_ids=prompt_inputs["input_ids"],
                attention_mask=prompt_inputs["attention_mask"],
                max_length=max_prompt_length,
                pad_token_id=pad_token_id,
                left_pad=True,
                truncation=truncation,
            )
            teacher_prompts.append(prompt_ids)
            teacher_prompt_masks.append(prompt_attention_mask)

        teacher_prompt_ids = torch.cat(teacher_prompts, dim=0)
        teacher_prompt_attention_mask = torch.cat(teacher_prompt_masks, dim=0)
        responses = batch.batch["responses"]
        response_length = responses.size(-1)
        response_attention_mask = batch.batch["attention_mask"][:, -response_length:]
        teacher_input_ids = torch.cat([teacher_prompt_ids, responses], dim=-1)
        teacher_attention_mask = torch.cat(
            [teacher_prompt_attention_mask, response_attention_mask.to(teacher_prompt_attention_mask.dtype)], dim=-1
        )
        teacher_position_ids = compute_position_id_with_mask(teacher_attention_mask)

        teacher_sft_fields = self._build_teacher_sft_fields(batch, response_attention_mask)

        prefixed_teacher_fields = DataProto.from_dict(
            tensors={
                "teacher_input_ids": teacher_input_ids,
                "teacher_attention_mask": teacher_attention_mask,
                "teacher_position_ids": teacher_position_ids,
                "response_attention_mask": response_attention_mask,
                "opsd_distill_mask": distill_mask,
                **teacher_sft_fields,
            }
        )
        teacher_logprob_batch = DataProto.from_dict(
            tensors={
                "responses": responses,
                "input_ids": teacher_input_ids,
                "attention_mask": teacher_attention_mask,
                "position_ids": teacher_position_ids,
            }
        )
        return prefixed_teacher_fields, teacher_logprob_batch

    def _dump_opsd_audit_trainer_batch(
        self,
        batch: DataProto,
        audit_config: dict[str, Any],
        *,
        pre_opsd_actor_layout_sha256: list[str],
    ) -> None:
        global_step = int(self.global_steps)
        if not audit_is_enabled(audit_config, global_step):
            return

        response_length = batch.batch["responses"].shape[-1]
        summary = validate_opsd_layout(
            input_ids=batch.batch["input_ids"],
            attention_mask=batch.batch["attention_mask"],
            teacher_input_ids=batch.batch["teacher_input_ids"],
            teacher_attention_mask=batch.batch["teacher_attention_mask"],
            responses=batch.batch["responses"],
            response_attention_mask=batch.batch["response_attention_mask"],
            response_mask=batch.batch["response_mask"],
            distill_mask=batch.batch["opsd_distill_mask"],
            teacher_sft_mask=batch.batch.get("opsd_teacher_sft_mask"),
            position_ids=batch.batch["position_ids"],
            teacher_position_ids=batch.batch["teacher_position_ids"],
        )

        actor_prompt_ids = batch.batch["input_ids"][:, :-response_length]
        teacher_prompt_ids = batch.batch["teacher_input_ids"][:, :-response_length]
        responses = batch.batch["responses"]
        sample_count = responses.shape[0]
        post_opsd_actor_layout_sha256 = self._actor_layout_sha256(batch)
        if pre_opsd_actor_layout_sha256 != post_opsd_actor_layout_sha256:
            raise RuntimeError(
                "OPSD changed the actor token/attention/position layout while constructing "
                "teacher conditioning; refusing to continue because ground-truth-free same-prompt "
                "steering requires an exact pre/post layout match."
            )
        uids = batch.non_tensor_batch.get("uid")
        prompt_group_ids = batch.non_tensor_batch.get("prompt_group_id")
        records = []
        teacher_source = self._opsd_get("teacher_source", "ground_truth")
        for index in range(sample_count):
            def non_tensor_value(field_name: str) -> Any:
                values = batch.non_tensor_batch.get(field_name)
                if values is None:
                    return None
                if isinstance(values, (np.ndarray, list, tuple)):
                    value = values[index]
                else:
                    value = values
                if isinstance(value, np.generic):
                    value = value.item()
                return value

            reward_model = non_tensor_value("reward_model")
            if isinstance(reward_model, str):
                try:
                    reward_model = json.loads(reward_model)
                except json.JSONDecodeError:
                    pass
            extra_info = non_tensor_value("extra_info")
            if isinstance(extra_info, str):
                try:
                    extra_info = json.loads(extra_info)
                except json.JSONDecodeError:
                    pass

            def provenance_value(top_level_field: str, extra_info_field: str | None = None) -> Any:
                """Read source provenance after RLHFDataset column projection.

                RLHFDataset retains ``extra_info`` but does not guarantee that
                arbitrary top-level source columns survive batching. Prefer a
                retained top-level value, then use the explicitly duplicated
                provenance value from ``extra_info``.
                """

                value = non_tensor_value(top_level_field)
                if value is not None:
                    return value
                if isinstance(extra_info, dict):
                    return extra_info.get(extra_info_field or top_level_field)
                return None

            reward_ground_truth = (
                reward_model.get("ground_truth") if isinstance(reward_model, dict) else None
            )
            record = {
                "audit_sample_index": index,
                "uid": None if uids is None else str(uids[index]),
                "prompt_group_id": None if prompt_group_ids is None else str(prompt_group_ids[index]),
                "data_source": non_tensor_value("data_source"),
                "source_dataset": provenance_value("source_dataset"),
                "source_row_index": provenance_value("source_row_index"),
                "ground_truth_field": str(self._opsd_get("ground_truth_field", "ground_truth_answer")),
                "source_solution": non_tensor_value("solution"),
                "source_answer": provenance_value("Answer", "source_answer"),
                "source_cot_reason_present": bool(
                    "COT_Reason" in batch.non_tensor_batch
                    or provenance_value("COT_Reason", "source_cot_reason_present")
                ),
                "reward_ground_truth": reward_ground_truth,
                "actor_input_ids": batch.batch["input_ids"][index],
                "teacher_input_ids": batch.batch["teacher_input_ids"][index],
                "actor_prompt_ids": actor_prompt_ids[index],
                "teacher_prompt_ids": teacher_prompt_ids[index],
                "response_ids": responses[index],
                "actor_attention_mask": batch.batch["attention_mask"][index],
                "teacher_attention_mask": batch.batch["teacher_attention_mask"][index],
                "response_attention_mask": batch.batch["response_attention_mask"][index],
                "response_mask": batch.batch["response_mask"][index],
                "distill_mask": batch.batch["opsd_distill_mask"][index],
                "actor_position_ids": batch.batch["position_ids"][index],
                "teacher_position_ids": batch.batch["teacher_position_ids"][index],
                "actor_prompt_text": self.tokenizer.decode(actor_prompt_ids[index], skip_special_tokens=False),
                "teacher_prompt_text": self.teacher_tokenizer.decode(
                    teacher_prompt_ids[index], skip_special_tokens=False
                ),
                "response_text": self.tokenizer.decode(responses[index], skip_special_tokens=False),
                "pre_opsd_actor_layout_sha256": pre_opsd_actor_layout_sha256[index],
                "post_opsd_actor_layout_sha256": post_opsd_actor_layout_sha256[index],
            }
            if "steering_source_candidate_mask" in batch.batch:
                record.update(
                    {
                        "steering_source_indices": batch.batch["steering_source_indices"][index],
                        "steering_source_candidate_mask": batch.batch[
                            "steering_source_candidate_mask"
                        ][index],
                        "steering_source_signs": batch.batch["steering_source_signs"][index],
                        "steering_source_response_mask": batch.batch[
                            "steering_source_response_mask"
                        ][index],
                    }
                )
            if "steering_source_outcome_sign" in batch.batch:
                record["steering_source_outcome_sign"] = batch.batch[
                    "steering_source_outcome_sign"
                ][index]
            if "opsd_teacher_sft_mask" in batch.batch:
                teacher_sft_mask = batch.batch["opsd_teacher_sft_mask"][index]
                record.update(
                    {
                        "teacher_sft_mask": teacher_sft_mask,
                        "teacher_sft_success_value": batch.batch["opsd_teacher_sft_success_values"][index],
                        "teacher_sft_success": batch.batch["opsd_teacher_sft_success"][index],
                        "teacher_sft_think_end_exclusive": batch.batch[
                            "opsd_teacher_sft_think_end_exclusive"
                        ][index],
                        "teacher_sft_target_text": self.teacher_tokenizer.decode(
                            responses[index][teacher_sft_mask.bool()],
                            skip_special_tokens=False,
                        ),
                    }
                )
            if teacher_source == "ground_truth":
                record["ground_truth_answer"] = self._get_ground_truth_answer(batch, index)
            for tensor_name in (
                "token_level_scores",
                "token_level_rewards",
                "advantages",
                "rollout_log_probs",
                "old_log_probs",
                "teacher_old_log_probs",
                "student_behavior_log_probs",
            ):
                if tensor_name in batch.batch:
                    record[tensor_name] = batch.batch[tensor_name][index]
            for field_name in ("acc", "opsd_correct", "reward", "finish_reason", "stop_reason"):
                if field_name in batch.non_tensor_batch:
                    value = batch.non_tensor_batch[field_name][index]
                    if isinstance(value, np.generic):
                        value = value.item()
                    record[f"reward_extra_{field_name}"] = value
            records.append(record)

        audit_output_dir = self._opsd_audit_output_dir(audit_config)
        step_dir = audit_output_dir / f"step_{global_step:06d}"
        write_json(
            step_dir / "trainer_batch.json",
            {
                "record_type": "trainer_batch",
                "global_step": global_step,
                "optimizer_updates_completed": global_step - 1,
                "trainer_updates_completed_before_step": global_step - 1,
                "summary": summary,
                "temperature": float(self.config.actor_rollout_ref.rollout.temperature),
                "top_p": float(self.config.actor_rollout_ref.rollout.get("top_p", 1.0)),
                "top_k": int(self.config.actor_rollout_ref.rollout.get("top_k", -1)),
                "generation_model": "actor",
                "generation_conditioning": "original_prompt",
                "actor_layout_unchanged_by_opsd": True,
                "teacher_conditioning": (
                    "steering_vector"
                    if self._opsd_get("sdpo_conditioning_mode", "prompt_append") == "steering"
                    else teacher_source
                ),
                "teacher_prompt_identical_to_actor": bool(
                    torch.equal(batch.batch["teacher_input_ids"], batch.batch["input_ids"])
                    and torch.equal(
                        batch.batch["teacher_attention_mask"], batch.batch["attention_mask"]
                    )
                    and torch.equal(batch.batch["teacher_position_ids"], batch.batch["position_ids"])
                ),
                "teacher_sft": {
                    "enabled": float(self._opsd_get("teacher_sft_weight", 0.0) or 0.0) > 0.0,
                    "weight": float(self._opsd_get("teacher_sft_weight", 0.0) or 0.0),
                    "target_scope": str(
                        self._opsd_get("teacher_sft_target_scope", "thinking_and_answer")
                    ),
                    "success_field": str(self._opsd_get("teacher_sft_success_field", "acc")),
                    "success_threshold": float(
                        self._opsd_get("teacher_sft_success_threshold", 0.5)
                    ),
                    "think_end_tag": str(self._opsd_get("teacher_sft_think_end_tag", "</think>")),
                    "think_end_token_ids": self._get_teacher_sft_think_end_token_ids(),
                },
                "behavior_logprob_source": self._opsd_get("behavior_logprob_source", "rollout"),
                "advantage_estimator": str(self.config.algorithm.adv_estimator),
                "norm_adv_by_std_in_grpo": bool(
                    OmegaConf.select(self.config, "algorithm.norm_adv_by_std_in_grpo", default=True)
                ),
                "use_kl_in_reward": bool(self.config.algorithm.use_kl_in_reward),
                "actor_model_path": str(self.config.actor_rollout_ref.model.path),
                "teacher_model_path": str(
                    OmegaConf.select(self.config, "actor_rollout_ref.opsd_teacher.model.path")
                ),
                "actor_pad_token_id": self.tokenizer.pad_token_id,
                "actor_eos_token_id": self.tokenizer.eos_token_id,
                "teacher_pad_token_id": self.teacher_tokenizer.pad_token_id,
                "teacher_eos_token_id": self.teacher_tokenizer.eos_token_id,
                "actor_chat_template_sha256": hashlib.sha256(
                    str(getattr(self.tokenizer, "chat_template", None)).encode()
                ).hexdigest(),
                "teacher_chat_template_sha256": hashlib.sha256(
                    str(getattr(self.teacher_tokenizer, "chat_template", None)).encode()
                ).hexdigest(),
                "opsd_config": OmegaConf.to_container(self.opsd_config, resolve=True),
                "records": records,
            },
        )
        print(
            "[OPSD_AUDIT_LAYOUT] "
            f"step={global_step} status=PASS batch_size={summary['batch_size']} "
            f"sampled_tokens={summary['sampled_response_tokens']} rlvr_tokens={summary['rlvr_tokens']} "
            f"distill_tokens={summary['distill_tokens']} sft_tokens={summary.get('teacher_sft_tokens', 0)} "
            f"path={step_dir / 'trainer_batch.json'}"
        )

    def _prepare_opsd_batch(self, batch: DataProto) -> DataProto:
        audit_config = self._opsd_audit_config()
        audit_active = audit_is_enabled(audit_config, int(self.global_steps))
        pre_opsd_actor_layout_sha256 = (
            self._actor_layout_sha256(batch) if audit_active else None
        )
        teacher_fields, teacher_logprob_batch = self._build_teacher_conditioned_batch(batch)
        batch = batch.union(teacher_fields)

        opsd_mode = self._opsd_get("mode", "opsd")
        actor_objective = self._opsd_get("actor_objective", "direct_reverse_kl")
        log_diagnostics = self._opsd_get("log_diagnostics", False)

        if opsd_mode == "opsd_rlvr" or log_diagnostics:
            teacher_old_log_probs = self._compute_teacher_log_probs(teacher_logprob_batch)
            batch = batch.union(DataProto.from_dict(tensors={"teacher_old_log_probs": teacher_old_log_probs}))

        if opsd_mode == "opsd_rlvr" or actor_objective == "negative_kl_advantage":
            behavior_logprob_source = self._opsd_get("behavior_logprob_source", "rollout")
            if behavior_logprob_source == "rollout":
                if "rollout_log_probs" not in batch.batch:
                    raise KeyError(
                        "algorithm.opsd.behavior_logprob_source=rollout requires rollout_log_probs; "
                        "refusing to silently substitute recomputed actor probabilities."
                    )
                student_behavior = batch.batch["rollout_log_probs"]
            elif behavior_logprob_source == "recompute":
                if "old_log_probs" in batch.batch:
                    student_behavior = batch.batch["old_log_probs"]
                else:
                    student_behavior = self.actor_rollout_wg.compute_log_prob(batch).batch["old_log_probs"]
            else:
                raise ValueError(f"Unsupported OPSD behavior_logprob_source={behavior_logprob_source!r}.")
            student_behavior_proto = DataProto.from_dict(tensors={"student_behavior_log_probs": student_behavior})
            batch = batch.union(student_behavior_proto)

        batch.batch["opsd_audit_sample_index"] = torch.arange(
            batch.batch.batch_size[0], dtype=torch.int64, device=batch.batch.device
        )

        if audit_config.get("enabled", False):
            resolved_audit_output_dir = self._opsd_audit_output_dir(audit_config)
            audit_config = dict(audit_config)
            audit_config["output_dir"] = str(resolved_audit_output_dir)
            self._dump_opsd_audit_trainer_batch(
                batch,
                audit_config,
                pre_opsd_actor_layout_sha256=pre_opsd_actor_layout_sha256,
            )

        token_kl_logging_config = self._opsd_token_kl_logging_config()
        if token_kl_logging_config.get("enabled", False):
            token_kl_logging_config = dict(token_kl_logging_config)
            token_kl_logging_config["output_dir"] = str(
                self._opsd_token_kl_output_dir(token_kl_logging_config)
            )

        gap_diagnostics_config = self._opsd_gap_diagnostics_config()
        if gap_diagnostics_config.get("enabled", False):
            gap_diagnostics_config = dict(gap_diagnostics_config)
            gap_diagnostics_config["output_dir"] = str(
                self._opsd_gap_output_dir(gap_diagnostics_config)
            )

        combined_token_num = (
            batch.batch["attention_mask"].sum(dim=-1) + batch.batch["teacher_attention_mask"].sum(dim=-1)
        ).tolist()
        batch.meta_info["global_token_num"] = combined_token_num
        batch.meta_info["opsd_config"] = OmegaConf.to_container(self.opsd_config, resolve=True)
        batch.meta_info["opsd_audit_config"] = audit_config
        batch.meta_info["opsd_token_kl_logging_config"] = token_kl_logging_config
        batch.meta_info["opsd_gap_diagnostics_config"] = gap_diagnostics_config
        batch.meta_info["global_steps"] = int(self.global_steps)
        return batch

    def _maybe_dump_pre_actor_rollout(self, batch: DataProto) -> None:
        rollout_data_dir = self.config.trainer.get("rollout_data_dir")
        if not rollout_data_dir:
            return
        if getattr(self, "_opsd_pre_actor_dump_step", None) == self.global_steps:
            return

        reward_extra_keys = batch.meta_info.get("reward_extra_keys", [])
        reward_extra_infos_dict = {key: batch.non_tensor_batch[key] for key in reward_extra_keys}
        pre_actor_rollout_dir = str(Path(rollout_data_dir) / "pre_actor")
        self._log_rollout_data(batch, reward_extra_infos_dict, {}, pre_actor_rollout_dir)
        self._opsd_pre_actor_dump_step = self.global_steps

    def _update_actor(self, batch: DataProto) -> DataProto:
        batch = self._prepare_opsd_batch(batch)
        self._maybe_dump_pre_actor_rollout(batch)
        actor_output = super()._update_actor(batch)

        diagnostics = self._compute_opsd_diagnostics(batch)
        if diagnostics is not None:
            _, diag_metrics = diagnostics
            actor_output.meta_info.setdefault("metrics", {}).update(
                {f"actor/{key}": value for key, value in diag_metrics.items()}
            )
        return actor_output

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        reward_extra_infos_to_dump = dict(reward_extra_infos_dict)
        diagnostics = self._compute_opsd_diagnostics(batch)
        if diagnostics is not None:
            per_sample, diag_metrics = diagnostics
            reward_extra_infos_to_dump.update(per_sample)
            metric_parts = []
            for key, value in diag_metrics.items():
                if isinstance(value, float) and np.isnan(value):
                    metric_parts.append(f"{key}=nan")
                else:
                    metric_parts.append(f"{key}={value:.6f}")
            print(f"[OPSD DIAG] step={self.global_steps} " + " ".join(metric_parts))

        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            if "opsd_verifier_reward" in reward_extra_infos_to_dump:
                scores = [float(x) for x in reward_extra_infos_to_dump["opsd_verifier_reward"]]
            else:
                scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            if "request_id" in batch.non_tensor_batch and "request_id" not in reward_extra_infos_to_dump:
                reward_extra_infos_to_dump["request_id"] = batch.non_tensor_batch["request_id"].tolist()
            if "stop_reason" in batch.non_tensor_batch and "stop_reason" not in reward_extra_infos_to_dump:
                reward_extra_infos_to_dump["stop_reason"] = batch.non_tensor_batch["stop_reason"].tolist()
            if "finish_reason" in batch.non_tensor_batch and "finish_reason" not in reward_extra_infos_to_dump:
                reward_extra_infos_to_dump["finish_reason"] = batch.non_tensor_batch["finish_reason"].tolist()

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )
