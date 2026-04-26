from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from recipe.opsd.teacher_utils import select_sdpo_teacher_indices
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
    def __init__(self, *args, reward_fn=None, val_reward_fn=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.opsd_config = self.config.algorithm.opsd
        self.apply_chat_template_kwargs = dict(self.config.data.get("apply_chat_template_kwargs", {}))
        self._opsd_ground_truth_lookup: dict[str, str] | None = None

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
            teacher_log_probs = self.actor_rollout_wg.compute_log_prob(teacher_logprob_batch).batch["old_log_probs"]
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

    def _iter_train_files(self) -> list[str]:
        train_files = self.config.data.train_files
        if isinstance(train_files, str):
            return [train_files]
        return [str(path) for path in train_files]

    def _normalize_line_number_key(self, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, bytes):
            value = value.decode()
        if isinstance(value, str):
            stripped = value.strip()
            try:
                decoded = json.loads(stripped)
                if isinstance(decoded, str):
                    return decoded
            except Exception:
                pass
            return stripped
        return str(value)

    def _load_opsd_ground_truth_lookup(self) -> dict[str, str]:
        if self._opsd_ground_truth_lookup is not None:
            return self._opsd_ground_truth_lookup

        lookup: dict[str, str] = {}
        field = self._opsd_get("ground_truth_field", "ground_truth_answer")

        for dataset_idx, path_str in enumerate(self._iter_train_files()):
            path = Path(path_str)
            suffix = path.suffix.lower()
            if suffix in {".jsonl", ".json"}:
                with path.open() as f:
                    for line_idx, line in enumerate(f):
                        row = json.loads(line)
                        if field in row and row[field] is not None:
                            lookup[f"{dataset_idx}-{line_idx}"] = str(row[field])
            else:
                raise NotImplementedError(
                    "OPSD fallback ground-truth lookup currently supports only JSON/JSONL train files, "
                    f"got {path}"
                )

        self._opsd_ground_truth_lookup = lookup
        return lookup

    def _get_ground_truth_answer_from_line_number(self, batch: DataProto, index: int) -> str | None:
        extra_infos = batch.non_tensor_batch.get("extra_info")
        if extra_infos is None:
            return None

        extra_info = extra_infos[index]
        if not isinstance(extra_info, dict):
            return None

        line_number_key = self._normalize_line_number_key(extra_info.get("line_number"))
        if line_number_key is None:
            return None

        lookup = self._load_opsd_ground_truth_lookup()
        return lookup.get(line_number_key)

    def _get_ground_truth_answer(self, batch: DataProto, index: int) -> str:
        field = self._opsd_get("ground_truth_field", "ground_truth_answer")
        current: Any = batch.non_tensor_batch
        for part in field.split("."):
            if isinstance(current, dict):
                if part not in current:
                    fallback = self._get_ground_truth_answer_from_line_number(batch, index)
                    if fallback is not None:
                        return fallback
                    raise KeyError(f"Missing OPSD ground-truth field '{field}' in non_tensor_batch.")
                current = current[part]
            elif isinstance(current, np.ndarray):
                current = current[index]
                if isinstance(current, dict):
                    if part not in current:
                        fallback = self._get_ground_truth_answer_from_line_number(batch, index)
                        if fallback is not None:
                            return fallback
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

        distill_active_tensor = torch.as_tensor(distill_active, dtype=response_mask.dtype).unsqueeze(-1)
        distill_mask = response_mask * distill_active_tensor
        distill_mask = self._apply_distill_response_cap(distill_mask)
        return teacher_instructions, distill_mask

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
        if "raw_prompt" not in batch.non_tensor_batch:
            raise KeyError("OPSD requires data.return_raw_chat=True so raw_prompt is available in the batch.")

        response_mask = batch.batch.get("response_mask")
        if response_mask is None:
            response_mask = compute_response_mask(batch)
        response_mask = response_mask.float()

        opsd_max_prompt_length = OmegaConf.select(self.config, "algorithm.opsd.max_prompt_length")
        max_prompt_length = opsd_max_prompt_length or self.config.data.max_prompt_length
        opsd_truncation = OmegaConf.select(self.config, "algorithm.opsd.truncation")
        truncation = opsd_truncation or self.config.data.get("truncation", "error")
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id

        teacher_source = self._opsd_get("teacher_source", "ground_truth")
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
                self.tokenizer,
                teacher_messages,
                tokenize=False,
                add_generation_prompt=True,
                **teacher_apply_kwargs,
            )
            prompt_inputs = self.tokenizer(teacher_prompt, return_tensors="pt", add_special_tokens=False)
            prompt_ids, prompt_attention_mask = postprocess_data(
                input_ids=prompt_inputs["input_ids"],
                attention_mask=prompt_inputs["attention_mask"],
                max_length=max_prompt_length,
                pad_token_id=pad_token_id,
                left_pad=False,
                truncation=truncation,
            )
            teacher_prompts.append(prompt_ids)
            teacher_prompt_masks.append(prompt_attention_mask)

        teacher_prompt_ids = torch.cat(teacher_prompts, dim=0)
        teacher_prompt_attention_mask = torch.cat(teacher_prompt_masks, dim=0)
        responses = batch.batch["responses"]
        teacher_input_ids = torch.cat([teacher_prompt_ids, responses], dim=-1)
        teacher_attention_mask = torch.cat([teacher_prompt_attention_mask, response_mask], dim=-1)
        teacher_position_ids = compute_position_id_with_mask(teacher_attention_mask)

        prefixed_teacher_fields = DataProto.from_dict(
            tensors={
                "teacher_input_ids": teacher_input_ids,
                "teacher_attention_mask": teacher_attention_mask,
                "teacher_position_ids": teacher_position_ids,
                "opsd_distill_mask": distill_mask,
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

    def _prepare_opsd_batch(self, batch: DataProto) -> DataProto:
        teacher_fields, teacher_logprob_batch = self._build_teacher_conditioned_batch(batch)
        batch = batch.union(teacher_fields)

        opsd_mode = self._opsd_get("mode", "opsd")
        log_diagnostics = self._opsd_get("log_diagnostics", False)

        if opsd_mode == "opsd_rlvr" or log_diagnostics:
            teacher_old_log_probs = self.actor_rollout_wg.compute_log_prob(teacher_logprob_batch).batch["old_log_probs"]
            batch = batch.union(DataProto.from_dict(tensors={"teacher_old_log_probs": teacher_old_log_probs}))

        if opsd_mode == "opsd_rlvr":
            behavior_logprob_source = self._opsd_get("behavior_logprob_source", "rollout")
            if behavior_logprob_source == "rollout" and "rollout_log_probs" in batch.batch:
                student_behavior = batch.batch["rollout_log_probs"]
            elif "old_log_probs" in batch.batch:
                student_behavior = batch.batch["old_log_probs"]
            else:
                student_behavior = self.actor_rollout_wg.compute_log_prob(batch).batch["old_log_probs"]
            student_behavior_proto = DataProto.from_dict(tensors={"student_behavior_log_probs": student_behavior})
            batch = batch.union(student_behavior_proto)

        combined_token_num = (
            batch.batch["attention_mask"].sum(dim=-1) + batch.batch["teacher_attention_mask"].sum(dim=-1)
        ).tolist()
        batch.meta_info["global_token_num"] = combined_token_num
        batch.meta_info["opsd_config"] = OmegaConf.to_container(self.opsd_config, resolve=True)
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
