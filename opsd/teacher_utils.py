from __future__ import annotations

from collections import defaultdict
from typing import Any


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

    if len(uids) != len(correct):
        raise ValueError(f"uids/correct length mismatch: {len(uids)} vs {len(correct)}")

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, uid in enumerate(uids):
        groups[str(uid)].append(idx)

    teacher_indices: list[int | None] = [None] * len(uids)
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

            teacher_indices[idx] = candidate_indices[0]
            distill_active[idx] = True

    return teacher_indices, distill_active
