"""Fail-fast OPSD audit helpers.

The production OPSD path deliberately emits primitive tensors and arithmetic
terms.  The verifier under ``smoke_tests/opsd_audit`` recomputes the objective
without importing this module, so the audit is not merely asking production
helpers to check themselves.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import torch


def audit_is_enabled(audit_config: dict[str, Any] | None, global_step: int) -> bool:
    if not audit_config or not audit_config.get("enabled", False):
        return False
    return int(global_step) in {int(step) for step in audit_config.get("global_steps", [])}


def token_kl_logging_is_enabled(config: dict[str, Any] | None, global_step: int) -> bool:
    """Return whether the bounded token reverse-KL ledger is active this step."""

    if not config or not config.get("enabled", False):
        return False
    step = int(global_step)
    start_step = int(config.get("start_step", 1))
    end_step = config.get("end_step")
    interval_steps = int(config.get("interval_steps", 1))
    if step < start_step or (end_step is not None and step > int(end_step)):
        return False
    return (step - start_step) % interval_steps == 0


def gap_diagnostics_is_enabled(config: dict[str, Any] | None, global_step: int) -> bool:
    """Return whether sequence-level steering-gap diagnostics run this step."""

    if not config or not config.get("enabled", False):
        return False
    return int(global_step) % int(config.get("interval_steps", 1)) == 0


def _response_sequence_logprob_means(
    log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if log_probs.shape != response_mask.shape:
        raise ValueError(
            f"{name}/response_mask shape mismatch: "
            f"{tuple(log_probs.shape)} != {tuple(response_mask.shape)}"
        )
    valid = response_mask.bool()
    lengths = valid.sum(dim=-1)
    if torch.any(lengths <= 0):
        raise ValueError(f"{name} requires at least one actual response token per rollout")
    if not torch.isfinite(log_probs[valid]).all():
        raise ValueError(f"{name} contains non-finite values on actual response tokens")
    # Select/mask before reduction so arbitrary PAD sentinels cannot enter the
    # statistic through IEEE ``nan * 0`` behavior.
    selected = torch.where(valid, log_probs, torch.zeros_like(log_probs))
    return selected.float().sum(dim=-1) / lengths.float(), lengths


def build_sequence_gap_log_record(
    *,
    response_attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    actor_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    crossfit_teacher_log_probs: torch.Tensor | None,
    crossfit_available: torch.Tensor,
    outcome_sign: torch.Tensor,
    crossfit_fold: torch.Tensor,
    prompt_group: torch.Tensor,
    sample_indices: torch.Tensor,
) -> dict[str, Any]:
    """Build an auditable full-microbatch, response-only gap record."""

    expected = tuple(response_mask.shape)
    for name, tensor in {
        "response_attention_mask": response_attention_mask,
        "actor_log_probs": actor_log_probs,
        "teacher_log_probs": teacher_log_probs,
    }.items():
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} != {expected}")
    if crossfit_teacher_log_probs is not None and tuple(crossfit_teacher_log_probs.shape) != expected:
        raise ValueError(
            "crossfit_teacher_log_probs shape "
            f"{tuple(crossfit_teacher_log_probs.shape)} != {expected}"
        )
    if torch.any(response_mask.bool() & ~response_attention_mask.bool()):
        raise ValueError("gap diagnostic response_mask escaped response_attention_mask")

    batch_size = response_mask.size(0)
    row_tensors = {
        "crossfit_available": crossfit_available,
        "outcome_sign": outcome_sign,
        "crossfit_fold": crossfit_fold,
        "prompt_group": prompt_group,
        "sample_indices": sample_indices,
    }
    for name, tensor in row_tensors.items():
        if tensor.reshape(-1).numel() != batch_size:
            raise ValueError(f"{name} must contain one value per rollout")

    outcome_sign = outcome_sign.reshape(-1)
    crossfit_fold = crossfit_fold.reshape(-1)
    crossfit_available = crossfit_available.reshape(-1).bool()
    if torch.any((outcome_sign != 1) & (outcome_sign != -1)):
        raise ValueError("gap diagnostic outcome_sign must be exactly +1 or -1")
    if torch.any((crossfit_fold != 0) & (crossfit_fold != 1)):
        raise ValueError("gap diagnostic crossfit_fold must be exactly 0 or 1")

    actor_means, lengths = _response_sequence_logprob_means(
        actor_log_probs, response_mask, name="actor_log_probs"
    )
    teacher_means, teacher_lengths = _response_sequence_logprob_means(
        teacher_log_probs, response_mask, name="teacher_log_probs"
    )
    if not torch.equal(lengths, teacher_lengths):
        raise RuntimeError("actor and teacher gap diagnostics used different response lengths")
    crossfit_means = None
    if crossfit_teacher_log_probs is not None:
        crossfit_means, crossfit_lengths = _response_sequence_logprob_means(
            crossfit_teacher_log_probs,
            response_mask,
            name="crossfit_teacher_log_probs",
        )
        if not torch.equal(lengths, crossfit_lengths):
            raise RuntimeError("cross-fit teacher used different response lengths")

    samples = []
    for row in range(batch_size):
        crossfit_mean = None
        if crossfit_means is not None and bool(crossfit_available[row].item()):
            crossfit_mean = float(crossfit_means[row].detach().cpu().item())
        actor_mean = float(actor_means[row].detach().cpu().item())
        teacher_mean = float(teacher_means[row].detach().cpu().item())
        samples.append(
            {
                "sample_index": int(sample_indices.reshape(-1)[row].detach().cpu().item()),
                "prompt_group": int(prompt_group.reshape(-1)[row].detach().cpu().item()),
                "crossfit_fold": int(crossfit_fold[row].detach().cpu().item()),
                "correct": bool(outcome_sign[row].item() > 0),
                "outcome_sign": int(outcome_sign[row].detach().cpu().item()),
                "actual_response_token_count": int(lengths[row].detach().cpu().item()),
                "actor_logprob_mean": actor_mean,
                "teacher_logprob_mean": teacher_mean,
                "teacher_minus_actor_logprob_mean": teacher_mean - actor_mean,
                "crossfit_available": bool(crossfit_available[row].detach().cpu().item()),
                "crossfit_teacher_logprob_mean": crossfit_mean,
                "crossfit_teacher_minus_actor_logprob_mean": (
                    None if crossfit_mean is None else crossfit_mean - actor_mean
                ),
            }
        )
    return {
        "axis_scope": "response_only",
        "validity_source": "response_mask_and_response_attention_mask",
        "prompt_tokens_logged": 0,
        "masked_or_padded_response_tokens_logged": 0,
        "sample_count": len(samples),
        "samples": samples,
    }


def summarize_sequence_gap_samples(samples: list[dict[str, Any]]) -> dict[str, float]:
    """Recompute absolute class means and gap lift from sequence records."""

    if not samples:
        raise ValueError("cannot summarize an empty sequence-gap sample list")
    if len({int(sample["sample_index"]) for sample in samples}) != len(samples):
        raise ValueError("sequence-gap sample_index values must be unique")

    positive = [sample for sample in samples if bool(sample["correct"])]
    negative = [sample for sample in samples if not bool(sample["correct"])]
    metrics: dict[str, float] = {
        "sample_count": float(len(samples)),
        "positive_count": float(len(positive)),
        "negative_count": float(len(negative)),
        "crossfit_available_count": float(
            sum(bool(sample["crossfit_available"]) for sample in samples)
        ),
    }

    def mean(rows: list[dict[str, Any]], key: str) -> float:
        return sum(float(row[key]) for row in rows) / len(rows)

    def token_mean(rows: list[dict[str, Any]], key: str) -> float:
        denom = sum(int(row["actual_response_token_count"]) for row in rows)
        return sum(
            float(row[key]) * int(row["actual_response_token_count"]) for row in rows
        ) / denom

    if positive and negative:
        for policy, key in (
            ("actor", "actor_logprob_mean"),
            ("teacher", "teacher_logprob_mean"),
        ):
            pos_mean = mean(positive, key)
            neg_mean = mean(negative, key)
            token_pos_mean = token_mean(positive, key)
            token_neg_mean = token_mean(negative, key)
            metrics[f"{policy}_positive_logprob_mean"] = pos_mean
            metrics[f"{policy}_negative_logprob_mean"] = neg_mean
            metrics[f"{policy}_gap"] = pos_mean - neg_mean
            metrics[f"{policy}_positive_token_weighted_logprob_mean"] = token_pos_mean
            metrics[f"{policy}_negative_token_weighted_logprob_mean"] = token_neg_mean
            metrics[f"{policy}_token_weighted_gap"] = token_pos_mean - token_neg_mean
        metrics["teacher_gap_lift"] = metrics["teacher_gap"] - metrics["actor_gap"]
        metrics["teacher_token_weighted_gap_lift"] = (
            metrics["teacher_token_weighted_gap"] - metrics["actor_token_weighted_gap"]
        )
        metrics["positive_response_length_mean"] = mean(
            positive, "actual_response_token_count"
        )
        metrics["negative_response_length_mean"] = mean(
            negative, "actual_response_token_count"
        )

    crossfit_positive = [
        sample for sample in positive if bool(sample["crossfit_available"])
    ]
    crossfit_negative = [
        sample for sample in negative if bool(sample["crossfit_available"])
    ]
    if crossfit_positive and crossfit_negative:
        key = "crossfit_teacher_logprob_mean"
        pos_mean = mean(crossfit_positive, key)
        neg_mean = mean(crossfit_negative, key)
        actor_pos = mean(crossfit_positive, "actor_logprob_mean")
        actor_neg = mean(crossfit_negative, "actor_logprob_mean")
        token_pos = token_mean(crossfit_positive, key)
        token_neg = token_mean(crossfit_negative, key)
        actor_token_pos = token_mean(crossfit_positive, "actor_logprob_mean")
        actor_token_neg = token_mean(crossfit_negative, "actor_logprob_mean")
        metrics["crossfit_teacher_positive_logprob_mean"] = pos_mean
        metrics["crossfit_teacher_negative_logprob_mean"] = neg_mean
        metrics["crossfit_teacher_gap"] = pos_mean - neg_mean
        metrics["crossfit_actor_gap"] = actor_pos - actor_neg
        metrics["crossfit_teacher_gap_lift"] = (
            metrics["crossfit_teacher_gap"] - metrics["crossfit_actor_gap"]
        )
        metrics["crossfit_teacher_positive_token_weighted_logprob_mean"] = token_pos
        metrics["crossfit_teacher_negative_token_weighted_logprob_mean"] = token_neg
        metrics["crossfit_teacher_token_weighted_gap"] = token_pos - token_neg
        metrics["crossfit_actor_token_weighted_gap"] = (
            actor_token_pos - actor_token_neg
        )
        metrics["crossfit_teacher_token_weighted_gap_lift"] = (
            metrics["crossfit_teacher_token_weighted_gap"]
            - metrics["crossfit_actor_token_weighted_gap"]
        )

    by_prompt: dict[int, list[dict[str, Any]]] = {}
    for sample in samples:
        by_prompt.setdefault(int(sample["prompt_group"]), []).append(sample)
    prompt_actor_gaps = []
    prompt_teacher_gaps = []
    prompt_crossfit_actor_gaps = []
    prompt_crossfit_teacher_gaps = []
    for rows in by_prompt.values():
        prompt_positive = [row for row in rows if bool(row["correct"])]
        prompt_negative = [row for row in rows if not bool(row["correct"])]
        if prompt_positive and prompt_negative:
            prompt_actor_gaps.append(
                mean(prompt_positive, "actor_logprob_mean")
                - mean(prompt_negative, "actor_logprob_mean")
            )
            prompt_teacher_gaps.append(
                mean(prompt_positive, "teacher_logprob_mean")
                - mean(prompt_negative, "teacher_logprob_mean")
            )
            if all(bool(row["crossfit_available"]) for row in rows):
                prompt_crossfit_actor_gaps.append(
                    mean(prompt_positive, "actor_logprob_mean")
                    - mean(prompt_negative, "actor_logprob_mean")
                )
                prompt_crossfit_teacher_gaps.append(
                    mean(prompt_positive, "crossfit_teacher_logprob_mean")
                    - mean(prompt_negative, "crossfit_teacher_logprob_mean")
                )
    metrics["mixed_prompt_count"] = float(len(prompt_actor_gaps))
    if prompt_actor_gaps:
        metrics["prompt_balanced_actor_gap"] = sum(prompt_actor_gaps) / len(
            prompt_actor_gaps
        )
        metrics["prompt_balanced_teacher_gap"] = sum(prompt_teacher_gaps) / len(
            prompt_teacher_gaps
        )
        metrics["prompt_balanced_teacher_gap_lift"] = (
            metrics["prompt_balanced_teacher_gap"]
            - metrics["prompt_balanced_actor_gap"]
        )
    metrics["crossfit_mixed_prompt_count"] = float(len(prompt_crossfit_actor_gaps))
    if prompt_crossfit_actor_gaps:
        metrics["prompt_balanced_crossfit_actor_gap"] = sum(
            prompt_crossfit_actor_gaps
        ) / len(prompt_crossfit_actor_gaps)
        metrics["prompt_balanced_crossfit_teacher_gap"] = sum(
            prompt_crossfit_teacher_gaps
        ) / len(prompt_crossfit_teacher_gaps)
        metrics["prompt_balanced_crossfit_teacher_gap_lift"] = (
            metrics["prompt_balanced_crossfit_teacher_gap"]
            - metrics["prompt_balanced_crossfit_actor_gap"]
        )
    return metrics


def build_token_reverse_kl_log_record(
    *,
    response_ids: torch.Tensor,
    response_attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    distill_mask: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    sample_indices: torch.Tensor,
    max_samples: int,
    max_tokens_per_sample: int,
    advantage_shaping_mask: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    shaped_advantages: torch.Tensor | None = None,
    student_behavior_log_probs: torch.Tensor | None = None,
    policy_advantages: torch.Tensor | None = None,
) -> tuple[dict[str, Any], int]:
    """Build a bounded, response-only sampled reverse-KL ledger record.

    The sampled token quantity is ``log p_student(y) - log p_teacher(y)``.
    A negative value means the ground-conditioned teacher assigns more
    probability to the sampled token. Selection is by largest absolute value
    within each retained response, but output entries are ordered by response
    position so they can be read as a trace.

    Validity is determined only by explicit masks. Token identity is never used
    to identify padding because many causal tokenizers share PAD and EOS IDs.
    """

    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    if max_tokens_per_sample <= 0:
        raise ValueError(
            f"max_tokens_per_sample must be positive, got {max_tokens_per_sample}"
        )

    expected_shape = tuple(response_ids.shape)
    tensors = {
        "response_attention_mask": response_attention_mask,
        "response_mask": response_mask,
        "distill_mask": distill_mask,
        "student_log_probs": student_log_probs,
        "teacher_log_probs": teacher_log_probs,
    }
    if advantage_shaping_mask is not None:
        tensors["advantage_shaping_mask"] = advantage_shaping_mask
    if advantages is not None:
        tensors["advantages"] = advantages
    if shaped_advantages is not None:
        tensors["shaped_advantages"] = shaped_advantages
    if student_behavior_log_probs is not None:
        tensors["student_behavior_log_probs"] = student_behavior_log_probs
    if policy_advantages is not None:
        tensors["policy_advantages"] = policy_advantages
    for name, tensor in tensors.items():
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Token reverse-KL shape mismatch for {name}: "
                f"{tuple(tensor.shape)} != {expected_shape}"
            )
    if sample_indices.ndim != 1 or sample_indices.shape[0] != response_ids.shape[0]:
        raise ValueError(
            "sample_indices must have one value per response row, got "
            f"{tuple(sample_indices.shape)} for batch {response_ids.shape[0]}"
        )

    response_valid = response_mask.bool()
    response_attended = response_attention_mask.bool()
    if torch.any(response_valid & ~response_attended):
        raise ValueError("Token reverse-KL response_mask escaped response_attention_mask")
    if torch.any(distill_mask.bool() & ~response_valid):
        raise ValueError("Token reverse-KL distill_mask escaped response_mask")
    if advantage_shaping_mask is not None and torch.any(
        advantage_shaping_mask.bool() & ~response_valid
    ):
        raise ValueError("Token reverse-KL advantage_shaping_mask escaped response_mask")

    reverse_kl = student_log_probs.detach() - teacher_log_probs.detach()
    valid_reverse_kl = reverse_kl[response_valid]
    if valid_reverse_kl.numel() and not torch.isfinite(valid_reverse_kl).all():
        raise ValueError("Token reverse-KL contains non-finite values on actual response tokens")

    eligible_rows = torch.nonzero(response_valid.any(dim=-1), as_tuple=False).flatten()
    selected_rows = eligible_rows[:max_samples]
    samples: list[dict[str, Any]] = []
    selected_token_count = 0
    for row_tensor in selected_rows:
        row = int(row_tensor.item())
        valid_positions = torch.nonzero(response_valid[row], as_tuple=False).flatten()
        keep_count = min(int(valid_positions.numel()), max_tokens_per_sample)
        if keep_count < int(valid_positions.numel()):
            local_order = torch.topk(
                reverse_kl[row, valid_positions].abs(),
                k=keep_count,
                largest=True,
                sorted=False,
            ).indices
            positions = valid_positions[local_order]
            positions = positions.sort().values
        else:
            positions = valid_positions

        ids = response_ids[row, positions].detach().cpu().tolist()
        student_values = student_log_probs[row, positions].detach().float().cpu().tolist()
        teacher_values = teacher_log_probs[row, positions].detach().float().cpu().tolist()
        reverse_values = reverse_kl[row, positions].detach().float().cpu().tolist()
        distill_values = distill_mask[row, positions].detach().bool().cpu().tolist()
        shaping_values = (
            [False] * keep_count
            if advantage_shaping_mask is None
            else advantage_shaping_mask[row, positions].detach().bool().cpu().tolist()
        )
        original_advantages = (
            [None] * keep_count
            if advantages is None
            else advantages[row, positions].detach().float().cpu().tolist()
        )
        updated_advantages = (
            [None] * keep_count
            if shaped_advantages is None
            else shaped_advantages[row, positions].detach().float().cpu().tolist()
        )
        behavior_values = (
            [None] * keep_count
            if student_behavior_log_probs is None
            else student_behavior_log_probs[row, positions].detach().float().cpu().tolist()
        )
        policy_advantage_values = (
            [None] * keep_count
            if policy_advantages is None
            else policy_advantages[row, positions].detach().float().cpu().tolist()
        )
        position_values = positions.detach().cpu().tolist()
        tokens = []
        for (
            position,
            token_id,
            student_value,
            teacher_value,
            reverse_value,
            distill_active,
            shaping_active,
            original_advantage,
            shaped_advantage,
            behavior_value,
            policy_advantage,
        ) in zip(
            position_values,
            ids,
            student_values,
            teacher_values,
            reverse_values,
            distill_values,
            shaping_values,
            original_advantages,
            updated_advantages,
            behavior_values,
            policy_advantage_values,
            strict=True,
        ):
            tokens.append(
                {
                    "response_position": int(position),
                    "token_id": int(token_id),
                    "student_log_prob": float(student_value),
                    "teacher_log_prob": float(teacher_value),
                    "student_behavior_log_prob": (
                        None if behavior_value is None else float(behavior_value)
                    ),
                    "sampled_reverse_kl": float(reverse_value),
                    "behavior_sampled_reverse_kl": (
                        None
                        if behavior_value is None
                        else float(behavior_value - teacher_value)
                    ),
                    "teacher_minus_student_log_prob": float(-reverse_value),
                    "distill_mask_active": bool(distill_active),
                    "advantage_shaping_mask_active": bool(shaping_active),
                    "original_advantage": (
                        None if original_advantage is None else float(original_advantage)
                    ),
                    "shaped_advantage": (
                        None if shaped_advantage is None else float(shaped_advantage)
                    ),
                    "advantage_delta": (
                        None
                        if original_advantage is None or shaped_advantage is None
                        else float(shaped_advantage - original_advantage)
                    ),
                    "policy_advantage": (
                        None if policy_advantage is None else float(policy_advantage)
                    ),
                }
            )

        selected_token_count += keep_count
        samples.append(
            {
                "sample_index": int(sample_indices[row].detach().cpu().item()),
                "batch_row": row,
                "actual_response_token_count": int(valid_positions.numel()),
                "logged_token_count": keep_count,
                "selection": "largest_absolute_sampled_reverse_kl_then_response_order",
                "tokens": tokens,
            }
        )

    if valid_reverse_kl.numel():
        summary = {
            "actual_response_token_count": int(valid_reverse_kl.numel()),
            "sampled_reverse_kl_mean": float(valid_reverse_kl.float().mean().item()),
            "sampled_reverse_kl_mean_abs": float(valid_reverse_kl.float().abs().mean().item()),
            "sampled_reverse_kl_min": float(valid_reverse_kl.float().min().item()),
            "sampled_reverse_kl_max": float(valid_reverse_kl.float().max().item()),
        }
    else:
        summary = {
            "actual_response_token_count": 0,
            "sampled_reverse_kl_mean": None,
            "sampled_reverse_kl_mean_abs": None,
            "sampled_reverse_kl_min": None,
            "sampled_reverse_kl_max": None,
        }

    return (
        {
            "axis_scope": "response_only",
            "validity_source": "response_mask_and_response_attention_mask",
            "sampled_reverse_kl_definition": "student_log_prob_minus_teacher_log_prob",
            "prompt_tokens_logged": 0,
            "masked_or_padded_response_tokens_logged": 0,
            "summary": summary,
            "selected_sample_count": len(samples),
            "selected_token_count": selected_token_count,
            "samples": samples,
        },
        len(samples),
    )


def distributed_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def distributed_world_size(group=None) -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size(group=group)
    return 1


def _json_value(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    try:
        json.dumps(value)
    except TypeError:
        return str(value)
    return value


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(_json_value(payload), f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, path)


def append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_json_value(payload), ensure_ascii=False, sort_keys=True))
        f.write("\n")
        f.flush()


def _mask_topology(mask: torch.Tensor) -> str:
    return "".join("1" if bool(item) else "0" for item in mask.detach().cpu().bool().tolist())


def _is_single_valid_island(mask: torch.Tensor) -> bool:
    values = mask.detach().cpu().bool().tolist()
    state = 0
    for value in values:
        if state == 0:
            if value:
                state = 1
        elif state == 1:
            if not value:
                state = 2
        elif value:
            return False
    return True


def _is_left_padded(mask: torch.Tensor) -> bool:
    values = mask.detach().cpu().bool().tolist()
    seen_valid = False
    for value in values:
        if value:
            seen_valid = True
        elif seen_valid:
            return False
    return True


def _is_right_padded(mask: torch.Tensor) -> bool:
    values = mask.detach().cpu().bool().tolist()
    seen_pad = False
    for value in values:
        if not value:
            seen_pad = True
        elif seen_pad:
            return False
    return True


def validate_opsd_layout(
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    teacher_input_ids: torch.Tensor,
    teacher_attention_mask: torch.Tensor,
    responses: torch.Tensor,
    response_attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    distill_mask: torch.Tensor,
    teacher_sft_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor,
    teacher_position_ids: torch.Tensor,
) -> dict[str, Any]:
    """Validate all mask, suffix, and position invariants for an OPSD batch."""

    batch_size, response_length = responses.shape
    expected_shapes = {
        "attention_mask": input_ids.shape,
        "teacher_attention_mask": teacher_input_ids.shape,
        "response_attention_mask": responses.shape,
        "response_mask": responses.shape,
        "distill_mask": responses.shape,
    }
    tensors = {
        "attention_mask": attention_mask,
        "teacher_attention_mask": teacher_attention_mask,
        "response_attention_mask": response_attention_mask,
        "response_mask": response_mask,
        "distill_mask": distill_mask,
    }
    if teacher_sft_mask is not None:
        expected_shapes["teacher_sft_mask"] = responses.shape
        tensors["teacher_sft_mask"] = teacher_sft_mask
    for name, expected in expected_shapes.items():
        if tuple(tensors[name].shape) != tuple(expected):
            raise ValueError(f"OPSD audit shape mismatch for {name}: {tuple(tensors[name].shape)} != {tuple(expected)}")
    if batch_size == 0 or response_length == 0:
        raise ValueError("OPSD audit requires a non-empty batch and response axis")

    if not torch.equal(input_ids[:, -response_length:], responses):
        raise ValueError("Actor input response suffix does not exactly equal responses")
    if not torch.equal(teacher_input_ids[:, -response_length:], responses):
        raise ValueError("Teacher input response suffix does not exactly equal responses")
    actor_response_attention = attention_mask[:, -response_length:].to(response_attention_mask.dtype)
    teacher_response_attention = teacher_attention_mask[:, -response_length:].to(response_attention_mask.dtype)
    if not torch.equal(actor_response_attention, response_attention_mask):
        raise ValueError("Actor response attention suffix differs from response_attention_mask")
    if not torch.equal(teacher_response_attention, response_attention_mask):
        raise ValueError("Teacher response attention suffix differs from actor response attention")

    if torch.any(response_mask > response_attention_mask):
        raise ValueError("response_mask must be a subset of response_attention_mask")
    if torch.any(distill_mask > response_mask):
        raise ValueError("opsd_distill_mask must be a subset of response_mask")
    if teacher_sft_mask is not None and torch.any(teacher_sft_mask > response_attention_mask):
        raise ValueError("opsd_teacher_sft_mask must be a subset of response_attention_mask")

    actor_prompt_mask = attention_mask[:, :-response_length]
    teacher_prompt_mask = teacher_attention_mask[:, :-response_length]
    failures: list[str] = []
    for index in range(batch_size):
        checks = (
            ("actor_prompt_left_pad", _is_left_padded(actor_prompt_mask[index]), actor_prompt_mask[index]),
            ("teacher_prompt_left_pad", _is_left_padded(teacher_prompt_mask[index]), teacher_prompt_mask[index]),
            ("response_right_pad", _is_right_padded(response_attention_mask[index]), response_attention_mask[index]),
            (
                "teacher_sft_right_pad",
                teacher_sft_mask is None or _is_right_padded(teacher_sft_mask[index]),
                response_attention_mask[index] if teacher_sft_mask is None else teacher_sft_mask[index],
            ),
            ("actor_single_island", _is_single_valid_island(attention_mask[index]), attention_mask[index]),
            (
                "teacher_single_island",
                _is_single_valid_island(teacher_attention_mask[index]),
                teacher_attention_mask[index],
            ),
        )
        for name, passed, mask in checks:
            if not passed:
                failures.append(f"sample={index} check={name} topology={_mask_topology(mask)}")
    if failures:
        raise ValueError("OPSD padding topology audit failed: " + "; ".join(failures[:8]))

    # Match VERL's compute_position_id_with_mask exactly. Left prompt padding
    # is clamped to zero; right response padding retains the final valid
    # position (a plateau). The latter is masked from attention but must not be
    # rewritten to zero by OPSD, because the default actor pathway does not do
    # so either.
    expected_actor_positions = torch.clamp(attention_mask.long().cumsum(dim=-1) - 1, min=0)
    expected_teacher_positions = torch.clamp(teacher_attention_mask.long().cumsum(dim=-1) - 1, min=0)
    if position_ids.ndim != 2 or teacher_position_ids.ndim != 2:
        raise NotImplementedError("OPSD text-only audit currently supports 2D position IDs only")
    def position_mismatch_message(
        name: str,
        actual: torch.Tensor,
        expected: torch.Tensor,
        mask: torch.Tensor,
    ) -> str:
        mismatch_indices = torch.nonzero(actual.long() != expected, as_tuple=False)
        details = []
        for sample_index, token_index in mismatch_indices[:8].detach().cpu().tolist():
            details.append(
                f"sample={sample_index} token={token_index} "
                f"attended={int(mask[sample_index, token_index].item())} "
                f"actual={int(actual[sample_index, token_index].item())} "
                f"expected={int(expected[sample_index, token_index].item())}"
            )
        attended_mismatches = int(
            ((actual.long() != expected) & mask.bool()).sum().detach().cpu().item()
        )
        return (
            f"{name} position IDs do not match VERL attention-mask recomputation: "
            f"mismatches={mismatch_indices.shape[0]} attended_mismatches={attended_mismatches}; "
            + "; ".join(details)
        )

    if not torch.equal(position_ids.long(), expected_actor_positions):
        raise ValueError(
            position_mismatch_message("Actor", position_ids, expected_actor_positions, attention_mask)
        )
    if not torch.equal(teacher_position_ids.long(), expected_teacher_positions):
        raise ValueError(
            position_mismatch_message(
                "Teacher", teacher_position_ids, expected_teacher_positions, teacher_attention_mask
            )
        )

    return {
        "batch_size": batch_size,
        "response_length": response_length,
        "actor_valid_tokens": int(attention_mask.sum().item()),
        "teacher_valid_tokens": int(teacher_attention_mask.sum().item()),
        "sampled_response_tokens": int(response_attention_mask.sum().item()),
        "rlvr_tokens": int(response_mask.sum().item()),
        "distill_tokens": int(distill_mask.sum().item()),
        "teacher_sft_tokens": 0 if teacher_sft_mask is None else int(teacher_sft_mask.sum().item()),
        "teacher_sft_sequences": (
            0 if teacher_sft_mask is None else int((teacher_sft_mask.sum(dim=-1) > 0).sum().item())
        ),
        "all_layout_checks_passed": True,
    }


def global_aggregation_info(mask: torch.Tensor, *, dp_group=None, loss_scale_factor: int | None = None) -> dict[str, Any]:
    """Return exact global denominators for an optimizer minibatch."""

    device = mask.device
    token_count = mask.detach().to(device=device, dtype=torch.float64).sum()
    sequence_count = (mask.detach().sum(dim=-1) > 0).to(device=device, dtype=torch.float64).sum()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(token_count, op=torch.distributed.ReduceOp.SUM, group=dp_group)
        torch.distributed.all_reduce(sequence_count, op=torch.distributed.ReduceOp.SUM, group=dp_group)
    return {
        "dp_size": distributed_world_size(dp_group),
        "batch_num_tokens": int(token_count.item()),
        "global_batch_size": int(sequence_count.item()),
        "loss_scale_factor": loss_scale_factor,
    }


def ppo_token_terms(
    *,
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    is_weights: torch.Tensor | None,
    clip_ratio_low: float,
    clip_ratio_high: float,
    clip_ratio_c: float,
) -> dict[str, torch.Tensor]:
    log_ratio = (log_prob - old_log_prob).clamp(min=-20.0, max=20.0)
    ratio = log_ratio.exp()
    pg_unclipped = -advantages * ratio
    clipped_ratio = ratio.clamp(min=1.0 - clip_ratio_low, max=1.0 + clip_ratio_high)
    pg_clipped_candidate = -advantages * clipped_ratio
    pg_clipped = torch.maximum(pg_unclipped, pg_clipped_candidate)
    pg_dual_candidate = -advantages * clip_ratio_c
    pg_dual = torch.minimum(pg_dual_candidate, pg_clipped)
    pg_selected = torch.where(advantages < 0, pg_dual, pg_clipped)
    pg_weighted = pg_selected if is_weights is None else pg_selected * is_weights
    return {
        "teacher_current_old_log_ratio_clamped": log_ratio,
        "teacher_current_old_ratio": ratio,
        "teacher_ratio_clipped": clipped_ratio,
        "teacher_pg_unclipped": pg_unclipped,
        "teacher_pg_clipped_candidate": pg_clipped_candidate,
        "teacher_pg_selected_before_is": pg_selected,
        "teacher_pg_after_is": pg_weighted,
    }


class BranchGradientAudit:
    """Count and summarize gradient contributions from one backward call."""

    def __init__(self, module: torch.nn.Module):
        self.calls = 0
        self.numel = 0
        self.sum = 0.0
        self.norm_sq = 0.0
        self._handles = []
        for parameter in module.parameters():
            if parameter.requires_grad:
                self._handles.append(parameter.register_hook(self._capture))

    def _capture(self, grad: torch.Tensor):
        detached = grad.detach().float()
        self.calls += 1
        self.numel += detached.numel()
        self.sum += detached.sum().item()
        self.norm_sq += detached.square().sum().item()
        return grad

    def close(self) -> dict[str, Any]:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        return {
            "hook_calls": self.calls,
            "gradient_numel": self.numel,
            "gradient_sum": self.sum,
            "gradient_norm": math.sqrt(max(self.norm_sq, 0.0)),
        }


def parameter_probe(module: torch.nn.Module) -> dict[str, Any]:
    """Capture one deterministic local parameter/gradient element."""

    for name, parameter in module.named_parameters():
        if parameter.numel() == 0:
            continue
        flat_parameter = parameter.detach().reshape(-1)
        flat_gradient = None if parameter.grad is None else parameter.grad.detach().reshape(-1)
        index = 0
        if flat_gradient is not None and flat_gradient.numel() > 0:
            index = int(flat_gradient.float().abs().argmax().item())
        return {
            "parameter_name": name,
            "local_index": index,
            "parameter_value": flat_parameter[index].float().item(),
            "gradient_value": None if flat_gradient is None else flat_gradient[index].float().item(),
        }
    return {"parameter_name": None, "local_index": None, "parameter_value": None, "gradient_value": None}
