from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

import torch


def assign_prompt_crossfit_folds(
    uids: list[Any], *, seed: int
) -> tuple[list[int], list[int], int]:
    """Assign each prompt UID to one stable two-fold cross-fit partition.

    Every rollout for a prompt receives the same fold and first-seen prompt
    group index. Hashing the UID rather than the rollout position keeps the
    assignment stable after VERL's token-balancing reorder.
    """

    if seed < 0:
        raise ValueError(f"cross-fit fold seed must be non-negative, got {seed}")
    uid_to_fold: dict[str, int] = {}
    uid_to_group: dict[str, int] = {}
    folds: list[int] = []
    groups: list[int] = []
    for uid in uids:
        key = str(uid)
        if key not in uid_to_fold:
            digest = hashlib.sha256(f"{seed}\0{key}".encode("utf-8")).digest()
            uid_to_fold[key] = int.from_bytes(digest[:8], "big") % 2
            uid_to_group[key] = len(uid_to_group)
        folds.append(uid_to_fold[key])
        groups.append(uid_to_group[key])
    return folds, groups, len(uid_to_group)


def find_last_token_subsequence(sequence: list[int], pattern: list[int]) -> int | None:
    """Return the final start index of ``pattern`` in ``sequence``."""

    if not pattern:
        raise ValueError("token subsequence pattern must be non-empty")
    if len(pattern) > len(sequence):
        return None
    for start in range(len(sequence) - len(pattern), -1, -1):
        if sequence[start : start + len(pattern)] == pattern:
            return start
    return None


def build_teacher_sft_mask(
    response_ids: torch.Tensor,
    response_attention_mask: torch.Tensor,
    success_mask: torch.Tensor,
    *,
    target_scope: str,
    think_end_token_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build successful-rollout SFT targets on the response token axis.

    ``thinking_only`` supervises tokens through and including the final
    ``</think>`` token sequence, while ``thinking_and_answer`` supervises every
    attended response token. A successful thinking-only target without the
    delimiter is rejected rather than silently including an answer span.

    Returns:
        sft_mask: Float mask with the same shape/device/dtype as the response
            attention mask.
        think_end_exclusive: Per-sequence exclusive token boundary, or ``-1``
            when no delimiter occurs in the attended response.
    """

    if response_ids.ndim != 2 or response_attention_mask.ndim != 2:
        raise ValueError("response_ids and response_attention_mask must be rank-2 tensors")
    if response_ids.shape != response_attention_mask.shape:
        raise ValueError(
            "response_ids/response_attention_mask shape mismatch: "
            f"{tuple(response_ids.shape)} vs {tuple(response_attention_mask.shape)}"
        )
    if success_mask.ndim != 1 or success_mask.shape[0] != response_ids.shape[0]:
        raise ValueError(
            "success_mask must have one value per response, got "
            f"{tuple(success_mask.shape)} for batch {response_ids.shape[0]}"
        )
    valid_scopes = {"thinking_only", "thinking_and_answer"}
    if target_scope not in valid_scopes:
        raise ValueError(f"target_scope must be one of {sorted(valid_scopes)}, got {target_scope!r}")
    if not think_end_token_ids:
        raise ValueError("think_end_token_ids must be non-empty")

    attention = response_attention_mask.bool()
    success = success_mask.bool()
    sft_mask = torch.zeros_like(response_attention_mask)
    boundaries = torch.full(
        (response_ids.shape[0],),
        -1,
        dtype=torch.int64,
        device=response_ids.device,
    )
    missing_successful: list[int] = []

    for index in range(response_ids.shape[0]):
        valid_length = int(attention[index].sum().item())
        expected_attention = torch.arange(
            response_ids.shape[1], device=response_ids.device
        ) < valid_length
        if not torch.equal(attention[index], expected_attention):
            raise ValueError(f"response_attention_mask row {index} is not right padded")

        valid_ids = response_ids[index, :valid_length].detach().cpu().tolist()
        delimiter_start = find_last_token_subsequence(valid_ids, think_end_token_ids)
        if delimiter_start is not None:
            boundaries[index] = delimiter_start + len(think_end_token_ids)

        if not success[index]:
            continue
        if target_scope == "thinking_only":
            if delimiter_start is None:
                missing_successful.append(index)
                continue
            target_end = int(boundaries[index].item())
        else:
            target_end = valid_length
        sft_mask[index, :target_end] = response_attention_mask[index, :target_end]

    if missing_successful:
        raise ValueError(
            "Successful thinking-only teacher SFT responses are missing the configured closing-think delimiter: "
            f"sample_indices={missing_successful}"
        )
    return sft_mask, boundaries


def select_sdpo_teacher_indices(
    uids: list[Any],
    correct: list[float],
    *,
    distill_only_failed: bool = True,
    exclude_self_success: bool = True,
) -> tuple[list[int | None], list[bool]]:
    """Select same-prompt successful rollouts to use as SDPO-style teacher feedback.

    Args:
        uids: Per-sample prompt identifiers. Samples with the same uid are rollouts from
            the same prompt.
        correct: Per-sample binary correctness values.
        distill_only_failed: When True, only failed samples receive a teacher.
        exclude_self_success: When True, successful samples cannot reuse themselves as a teacher.

    Returns:
        teacher_indices: For each sample, the selected successful peer index or None.
        distill_active: Whether distillation should be applied to the sample.
    """

    candidate_indices, distill_active = select_sdpo_teacher_candidate_indices(
        uids,
        correct,
        distill_only_failed=distill_only_failed,
        exclude_self_success=exclude_self_success,
        aggregation="first",
    )
    teacher_indices = [candidates[0] if candidates else None for candidates in candidate_indices]
    return teacher_indices, distill_active


def select_sdpo_teacher_candidate_indices(
    uids: list[Any],
    correct: list[float],
    *,
    distill_only_failed: bool = True,
    exclude_self_success: bool = True,
    aggregation: str = "first",
) -> tuple[list[list[int]], list[bool]]:
    """Select same-prompt successful rollout candidates for SDPO feedback."""

    if len(uids) != len(correct):
        raise ValueError(f"uids/correct length mismatch: {len(uids)} vs {len(correct)}")
    if aggregation not in {"first", "all"}:
        raise ValueError(f"Invalid SDPO teacher aggregation: {aggregation}")

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, uid in enumerate(uids):
        groups[str(uid)].append(idx)

    teacher_indices: list[list[int]] = [[] for _ in uids]
    distill_active: list[bool] = [False] * len(uids)

    for group_indices in groups.values():
        success_indices = [idx for idx in group_indices if float(correct[idx]) > 0.5]
        if not success_indices:
            continue

        for idx in group_indices:
            is_correct = float(correct[idx]) > 0.5
            if distill_only_failed and is_correct:
                continue

            candidate_indices = success_indices
            if exclude_self_success:
                candidate_indices = [candidate for candidate in candidate_indices if candidate != idx]
            if not candidate_indices and not distill_only_failed and is_correct and not exclude_self_success:
                candidate_indices = success_indices
            if not candidate_indices and not is_correct:
                candidate_indices = success_indices
            if not candidate_indices:
                continue

            if aggregation == "first":
                candidate_indices = candidate_indices[:1]
            teacher_indices[idx] = candidate_indices
            distill_active[idx] = True

    return teacher_indices, distill_active


def select_sdpo_caa_source_indices(
    uids: list[Any],
    correct: list[float],
    *,
    distill_only_failed: bool = False,
) -> tuple[list[list[int]], list[list[int]], list[bool]]:
    """Select same-prompt correct/incorrect rollout sets for CAA steering.

    Outcome-symmetric steering uses the default ``False``: once a mixed group
    yields a shared positive-minus-negative vector, every rollout in that group
    receives the identical source membership and distillation eligibility.
    ``True`` remains available only for analysis of the historical failed-only
    behavior.
    """

    if len(uids) != len(correct):
        raise ValueError(f"uids/correct length mismatch: {len(uids)} vs {len(correct)}")

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, uid in enumerate(uids):
        groups[str(uid)].append(idx)

    positive_indices: list[list[int]] = [[] for _ in uids]
    negative_indices: list[list[int]] = [[] for _ in uids]
    distill_active: list[bool] = [False] * len(uids)

    for group_indices in groups.values():
        positives = [idx for idx in group_indices if float(correct[idx]) > 0.5]
        negatives = [idx for idx in group_indices if float(correct[idx]) <= 0.5]
        if not positives or not negatives:
            continue

        for idx in group_indices:
            is_correct = float(correct[idx]) > 0.5
            if distill_only_failed and is_correct:
                continue
            positive_indices[idx] = positives
            negative_indices[idx] = negatives
            distill_active[idx] = True

    return positive_indices, negative_indices, distill_active
