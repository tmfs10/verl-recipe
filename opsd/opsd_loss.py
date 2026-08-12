import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F

from verl.trainer.ppo.core_algos import agg_loss


SparseTopKState = dict[str, torch.Tensor]


def build_sparse_topk_state(logits: torch.Tensor, *, topk: int, eps: float = 1e-8) -> SparseTopKState:
    """Build a compact top-k-plus-tail state from full logits.

    This keeps only the per-token top-k ids/log-probs plus one collapsed tail bucket.
    """

    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")

    vocab_size = logits.size(-1)
    support_k = min(topk, vocab_size)
    topk_logits, topk_ids = torch.topk(logits, k=support_k, dim=-1)
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
    topk_log_probs = topk_logits.float() - log_z.float()
    topk_probs = torch.exp(topk_log_probs)
    tail_prob = (1.0 - topk_probs.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    tail_log_prob = torch.log(tail_prob.clamp_min(eps))

    return {
        "topk_ids": topk_ids,
        "topk_log_probs": topk_log_probs,
        "topk_probs": topk_probs,
        "tail_prob": tail_prob,
        "tail_log_prob": tail_log_prob,
    }


def _coerce_sparse_state(
    state_or_logits: Mapping[str, torch.Tensor] | torch.Tensor,
    *,
    topk: int | None,
) -> SparseTopKState:
    if isinstance(state_or_logits, torch.Tensor):
        if topk is None:
            raise ValueError("topk must be provided when passing full logits into sparse OPSD helpers")
        return build_sparse_topk_state(state_or_logits, topk=topk)

    required_keys = {"topk_ids", "topk_log_probs", "topk_probs", "tail_prob", "tail_log_prob"}
    missing = required_keys.difference(state_or_logits.keys())
    if missing:
        raise ValueError(f"Sparse OPSD state is missing keys: {sorted(missing)}")
    return dict(state_or_logits)


def _build_unique_union_ids(
    student_ids: torch.Tensor,
    teacher_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    union_ids = torch.cat([student_ids, teacher_ids], dim=-1)
    sorted_ids, _ = union_ids.sort(dim=-1)
    is_new = torch.ones_like(sorted_ids, dtype=torch.bool)
    is_new[..., 1:] = sorted_ids[..., 1:] != sorted_ids[..., :-1]
    segment_ids = is_new.cumsum(dim=-1) - 1

    unique_ids = torch.zeros_like(sorted_ids)
    unique_ids.scatter_(dim=-1, index=segment_ids, src=sorted_ids)
    valid_bins = torch.arange(sorted_ids.size(-1), device=sorted_ids.device).view(
        *((1,) * (sorted_ids.dim() - 1)), -1
    ) < is_new.sum(dim=-1, keepdim=True)
    return unique_ids, valid_bins


def _lookup_sparse_values(
    *,
    support_ids: torch.Tensor,
    support_values: torch.Tensor,
    query_ids: torch.Tensor,
    missing_fill: torch.Tensor,
) -> torch.Tensor:
    matches = query_ids.unsqueeze(-1) == support_ids.unsqueeze(-2)
    fill_values = missing_fill.expand_as(query_ids).unsqueeze(-1)
    matched_values = torch.where(matches, support_values.unsqueeze(-2), fill_values)
    reduced = matched_values.amax(dim=-1)
    has_match = matches.any(dim=-1)
    return torch.where(has_match, reduced, missing_fill.expand_as(query_ids))


def compute_sparse_topk_tail_generalized_divergence(
    student_state_or_logits: Mapping[str, torch.Tensor] | torch.Tensor,
    teacher_state_or_logits: Mapping[str, torch.Tensor] | torch.Tensor,
    *,
    beta: float = 0.5,
    topk: int | None = None,
    eps: float = 1e-8,
    token_clip: float | None = None,
    clip_tail: bool = True,
) -> torch.Tensor:
    """Legacy sparse divergence helper; disabled for OPSD training.

    The old call path formed the explicit support from the union of actor and
    teacher top-k IDs, but appended each model's *own-top-k* residual as its
    tail. A token present only in the other model's top-k was therefore counted
    explicitly and again inside this residual. Those vectors are not a shared
    probability partition, so the resulting value is not a valid JSD/KL.
    Runtime OPSD configuration now rejects this objective and uses sampled
    reverse KL only. This helper remains temporarily for regression analysis.

    ``beta=0`` recovers forward KL ``KL(teacher || student)``, ``beta=1`` recovers
    reverse KL ``KL(student || teacher)``, and ``beta=0.5`` gives the standard JSD.
    When ``token_clip`` is set, clipping applies to the final token divergence by
    default. If ``clip_tail=False``, clipping is applied only to the explicit
    union-top-k support contribution and the collapsed tail bucket remains unclipped.
    """

    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if token_clip is not None and token_clip <= 0.0:
        raise ValueError(f"token_clip must be positive when set, got {token_clip}")

    student_state = _coerce_sparse_state(student_state_or_logits, topk=topk)
    teacher_state = _coerce_sparse_state(teacher_state_or_logits, topk=topk)

    if student_state["topk_ids"].shape != teacher_state["topk_ids"].shape:
        raise ValueError(
            "student/teacher sparse state ids must match in shape, got "
            f"{student_state['topk_ids'].shape} vs {teacher_state['topk_ids'].shape}"
        )

    union_ids, valid_bins = _build_unique_union_ids(student_state["topk_ids"], teacher_state["topk_ids"])
    zero_fill = union_ids.new_zeros(union_ids.shape, dtype=student_state["topk_probs"].dtype)
    sparse_student_probs = _lookup_sparse_values(
        support_ids=student_state["topk_ids"],
        support_values=student_state["topk_probs"],
        query_ids=union_ids,
        missing_fill=zero_fill,
    )
    sparse_teacher_probs = _lookup_sparse_values(
        support_ids=teacher_state["topk_ids"],
        support_values=teacher_state["topk_probs"],
        query_ids=union_ids,
        missing_fill=zero_fill,
    )
    sparse_student_probs = sparse_student_probs * valid_bins
    sparse_teacher_probs = sparse_teacher_probs * valid_bins

    student_dist = torch.cat([sparse_student_probs, student_state["tail_prob"]], dim=-1)
    teacher_dist = torch.cat([sparse_teacher_probs, teacher_state["tail_prob"]], dim=-1).detach()
    student_log_dist = torch.log(student_dist.clamp_min(eps))
    teacher_log_dist = torch.log(teacher_dist.clamp_min(eps))

    if beta == 0.0:
        pointwise_divergence = teacher_dist * (teacher_log_dist - student_log_dist)
    elif beta == 1.0:
        pointwise_divergence = student_dist * (student_log_dist - teacher_log_dist)
    else:
        beta_tensor = student_dist.new_tensor(beta)
        mixture = torch.lerp(student_dist, teacher_dist, beta_tensor)
        mixture_log_dist = torch.log(mixture.clamp_min(eps))
        student_term = student_dist * (student_log_dist - mixture_log_dist)
        teacher_term = teacher_dist * (teacher_log_dist - mixture_log_dist)
        pointwise_divergence = beta_tensor * teacher_term + (1.0 - beta_tensor) * student_term

    if token_clip is not None:
        if clip_tail:
            return pointwise_divergence.sum(dim=-1).clamp(max=token_clip)
        support_divergence = pointwise_divergence[..., :-1].sum(dim=-1)
        tail_divergence = pointwise_divergence[..., -1]
        return support_divergence.clamp(max=token_clip) + tail_divergence
    return pointwise_divergence.sum(dim=-1)


def compute_full_generalized_divergence(
    student_logits_or_log_probs: torch.Tensor,
    teacher_logits_or_log_probs: torch.Tensor,
    *,
    beta: float = 0.5,
    temperature: float = 1.0,
    inputs_are_log_probs: bool = False,
    token_clip: float | None = None,
) -> torch.Tensor:
    """Compute token-level generalized divergence on the full vocabulary support.

    This matches the released OPSD implementation when ``inputs_are_log_probs=False``:
    temperature scaling is applied before normalization, and beta endpoints recover
    forward / reverse KL. When ``inputs_are_log_probs=True``, the inputs are assumed
    to already be normalized log-probabilities.
    """

    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if token_clip is not None and token_clip <= 0.0:
        raise ValueError(f"token_clip must be positive when set, got {token_clip}")
    if student_logits_or_log_probs.shape != teacher_logits_or_log_probs.shape:
        raise ValueError(
            "student and teacher tensors must match, got "
            f"{student_logits_or_log_probs.shape} vs {teacher_logits_or_log_probs.shape}"
        )

    if inputs_are_log_probs:
        student_log_probs = student_logits_or_log_probs
        teacher_log_probs = teacher_logits_or_log_probs.detach()
    else:
        student_log_probs = F.log_softmax(student_logits_or_log_probs / temperature, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_logits_or_log_probs / temperature, dim=-1).detach()

    student_probs = torch.exp(student_log_probs)
    teacher_probs = torch.exp(teacher_log_probs)

    if beta == 0.0:
        pointwise_divergence = teacher_probs * (teacher_log_probs - student_log_probs)
    elif beta == 1.0:
        pointwise_divergence = student_probs * (student_log_probs - teacher_log_probs)
    else:
        beta_tensor = student_probs.new_tensor(beta)
        mixture = torch.lerp(student_probs, teacher_probs, beta_tensor)
        mixture_log_probs = torch.log(mixture.clamp_min(1e-8))
        student_term = student_probs * (student_log_probs - mixture_log_probs)
        teacher_term = teacher_probs * (teacher_log_probs - mixture_log_probs)
        pointwise_divergence = beta_tensor * teacher_term + (1.0 - beta_tensor) * student_term

    token_divergence = pointwise_divergence.sum(dim=-1)
    if token_clip is not None:
        token_divergence = token_divergence.clamp(max=token_clip)
    return token_divergence


def compute_sparse_topk_tail_jsd(
    student_state_or_logits: Mapping[str, torch.Tensor] | torch.Tensor,
    teacher_state_or_logits: Mapping[str, torch.Tensor] | torch.Tensor,
    *,
    topk: int | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute token-level JSD on union-top-k support plus one collapsed tail bucket."""

    return compute_sparse_topk_tail_generalized_divergence(
        student_state_or_logits,
        teacher_state_or_logits,
        beta=0.5,
        topk=topk,
        eps=eps,
    )


def compute_sampled_reverse_kl_token_estimate(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Per-token Monte Carlo estimate of reverse KL on sampled student tokens.

    This is the tokenwise quantity ``log p_student(y) - log p_teacher(y)``
    evaluated on the sampled student token ``y``.
    """

    if student_log_probs.shape != teacher_log_probs.shape:
        raise ValueError(
            "student_log_probs and teacher_log_probs must match, got "
            f"{student_log_probs.shape} vs {teacher_log_probs.shape}"
        )
    return student_log_probs - teacher_log_probs.detach()


def compute_sampled_reverse_kl_surrogate_token_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Tokenwise baseline-reduced score-function surrogate for reverse KL.

    A literal sampled reverse-KL value ``log p_student(y) - log p_teacher(y)``
    is not a good direct optimization loss when treating sampled tokens as
    fixed data. This surrogate yields the right first-order direction on the
    sampled student tokens while stopping gradient through the coefficient and
    teacher branch.

    The exact score-function coefficient contains ``+ 1``, but that term is an
    action-independent baseline because ``E_p[grad log p] == 0``. Omitting it
    leaves the expected reverse-KL gradient unchanged, reduces finite-sample
    variance, and makes an identical student/teacher pair produce exactly zero
    empirical gradient.
    """

    reverse_kl_estimate = compute_sampled_reverse_kl_token_estimate(student_log_probs, teacher_log_probs).detach()
    return reverse_kl_estimate * student_log_probs


def compute_negative_sampled_reverse_kl_advantages(
    student_current_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Return fixed token evidence ``log q_teacher - log p_current``.

    The student term is recomputed by the learner from the current unsteered
    actor. It is deliberately distinct from the rollout behavior log-probability,
    which remains the old-policy anchor in PPO. Both inputs are detached so the
    evidence cannot create a second gradient route.
    """

    if student_current_log_probs.shape != teacher_log_probs.shape:
        raise ValueError(
            "student_current_log_probs and teacher_log_probs must match, got "
            f"{student_current_log_probs.shape} vs {teacher_log_probs.shape}"
        )
    return (teacher_log_probs.detach() - student_current_log_probs.detach()).detach()


def compute_sparse_topk_alignment_metrics(
    student_state_or_logits: Mapping[str, torch.Tensor] | torch.Tensor,
    teacher_state_or_logits: Mapping[str, torch.Tensor] | torch.Tensor,
    *,
    topk: int | None = None,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Compute shift-insensitive teacher/student alignment metrics on compact sparse state."""

    student_state = _coerce_sparse_state(student_state_or_logits, topk=topk)
    teacher_state = _coerce_sparse_state(teacher_state_or_logits, topk=topk)

    student_topk_ids = student_state["topk_ids"]
    teacher_topk_ids = teacher_state["topk_ids"]
    support_k = student_topk_ids.size(-1)

    top1_match = (student_topk_ids[..., 0] == teacher_topk_ids[..., 0]).float()

    pairwise_matches = student_topk_ids.unsqueeze(-1) == teacher_topk_ids.unsqueeze(-2)
    intersection = pairwise_matches.any(dim=-1).sum(dim=-1).float()
    union_size = (2 * support_k) - intersection
    topk_jaccard = intersection / union_size.clamp_min(1.0)

    union_ids, valid_bins = _build_unique_union_ids(student_topk_ids, teacher_topk_ids)
    student_floor = student_state["topk_log_probs"].min(dim=-1, keepdim=True).values - 1.0
    teacher_floor = teacher_state["topk_log_probs"].min(dim=-1, keepdim=True).values - 1.0
    student_support = _lookup_sparse_values(
        support_ids=student_topk_ids,
        support_values=student_state["topk_log_probs"],
        query_ids=union_ids,
        missing_fill=student_floor.expand_as(union_ids),
    )
    teacher_support = _lookup_sparse_values(
        support_ids=teacher_topk_ids,
        support_values=teacher_state["topk_log_probs"],
        query_ids=union_ids,
        missing_fill=teacher_floor.expand_as(union_ids),
    )

    valid_bins_f = valid_bins.float()
    valid_count = valid_bins_f.sum(dim=-1).clamp_min(1.0)

    student_mean = (student_support * valid_bins_f).sum(dim=-1) / valid_count
    teacher_mean = (teacher_support * valid_bins_f).sum(dim=-1) / valid_count
    student_centered = (student_support - student_mean.unsqueeze(-1)) * valid_bins_f
    teacher_centered = (teacher_support - teacher_mean.unsqueeze(-1)) * valid_bins_f

    numerator = (student_centered * teacher_centered).sum(dim=-1)
    denominator = torch.sqrt(student_centered.pow(2).sum(dim=-1) * teacher_centered.pow(2).sum(dim=-1)).clamp_min(eps)
    centered_logit_pearson = torch.where(valid_count > 1.0, numerator / denominator, torch.ones_like(numerator))

    return {
        "top1_match": top1_match,
        "topk_jaccard": topk_jaccard,
        "centered_logit_pearson": centered_logit_pearson,
    }


def compute_teacher_is_weights(
    teacher_old_log_probs: torch.Tensor,
    student_behavior_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    mode: str,
    clip: float,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Compute detached off-policy IS weights for teacher RLVR."""

    if mode == "none":
        return None, {}

    if teacher_old_log_probs.shape != student_behavior_log_probs.shape:
        raise ValueError(
            "teacher_old_log_probs and student_behavior_log_probs must match, got "
            f"{teacher_old_log_probs.shape} vs {student_behavior_log_probs.shape}"
        )

    # ``response_mask`` is the sampling/attention mask here, not necessarily
    # the narrower RL loss mask.  A sequence likelihood ratio must include
    # every token sampled from the behavior policy.
    sampling_mask = response_mask
    log_ratio = teacher_old_log_probs - student_behavior_log_probs
    if mode == "token":
        safe_log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
        weights = torch.exp(safe_log_ratio)
        raw_log_weight = log_ratio[sampling_mask.bool()]
        unclipped_weight_values = weights[sampling_mask.bool()]
    elif mode == "sequence":
        # Sequence ratios must aggregate raw masked log-ratios before numerical
        # clipping. Per-token clipping destroys legitimate cancellation.
        raw_seq_log_ratio = (log_ratio * sampling_mask).sum(dim=-1, keepdim=True)
        seq_log_ratio = torch.clamp(raw_seq_log_ratio, min=-20.0, max=20.0)
        seq_weights = torch.exp(seq_log_ratio)
        weights = seq_weights.expand_as(log_ratio)
        valid_sequences = sampling_mask.sum(dim=-1, keepdim=True) > 0
        raw_log_weight = raw_seq_log_ratio[valid_sequences]
        unclipped_weight_values = seq_weights[valid_sequences]
    else:
        raise ValueError(f"Unsupported teacher IS mode: {mode}")

    weights = weights * sampling_mask
    unclipped_mean = unclipped_weight_values.mean() if unclipped_weight_values.numel() else weights.new_tensor(0.0)
    clipped_weight_values = unclipped_weight_values.clamp(max=clip)
    weights = weights.clamp(max=clip).detach()
    if clipped_weight_values.numel():
        ess = clipped_weight_values.sum().square() / clipped_weight_values.square().sum().clamp_min(1e-30)
        ess_fraction = ess / clipped_weight_values.numel()
        weight_min = clipped_weight_values.min()
        weight_max = clipped_weight_values.max()
        lower_floor_fraction = (raw_log_weight <= -20.0).float().mean()
        upper_floor_fraction = (raw_log_weight >= 20.0).float().mean()
        upper_clip_fraction = (unclipped_weight_values > clip).float().mean()
    else:
        ess = weights.new_tensor(0.0)
        ess_fraction = weights.new_tensor(0.0)
        weight_min = weights.new_tensor(0.0)
        weight_max = weights.new_tensor(0.0)
        lower_floor_fraction = weights.new_tensor(0.0)
        upper_floor_fraction = weights.new_tensor(0.0)
        upper_clip_fraction = weights.new_tensor(0.0)
    metrics = {
        "opsd/is_weight_mean": unclipped_mean.item(),
        "opsd/is_weight_max": weight_max.item(),
        "opsd/is_weight_min": weight_min.item(),
        "opsd/is_effective_sample_size": ess.item(),
        "opsd/is_effective_sample_size_fraction": ess_fraction.item(),
        "opsd/is_log_ratio_lower_floor_fraction": lower_floor_fraction.item(),
        "opsd/is_log_ratio_upper_floor_fraction": upper_floor_fraction.item(),
        "opsd/is_upper_clip_fraction": upper_clip_fraction.item(),
    }
    return weights, metrics


def shape_advantages_with_centered_teacher_evidence(
    advantages: torch.Tensor,
    teacher_evidence_scores: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    shaping_mask: torch.Tensor | None = None,
    scale: float = 1.0,
    normalize: str | None = None,
    clip_z: float | None = None,
    allow_token_sign_flip: bool = False,
    max_delta_fraction: float | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Redistribute response-level GRPO advantages over actual response tokens.

    ``teacher_evidence_scores`` is detached before use.  The centered shaping
    delta sums to zero independently for every response, so this changes only
    *where* the verifier-derived advantage is assigned, never its response
    total.  Tokens outside ``shaping_mask`` -- including every padded token --
    are bitwise unchanged.  Prompt tokens cannot enter this function because
    all tensors are defined solely on VERL's response axis.
    """

    if advantages.shape != teacher_evidence_scores.shape or advantages.shape != response_mask.shape:
        raise ValueError(
            "advantages, teacher_evidence_scores, and response_mask must have matching shapes, got "
            f"{advantages.shape}, {teacher_evidence_scores.shape}, and {response_mask.shape}"
        )
    if advantages.ndim != 2:
        raise ValueError(f"advantage shaping requires [batch, response] tensors, got {advantages.shape}")
    if not torch.isfinite(advantages).all() or not torch.isfinite(teacher_evidence_scores).all():
        raise ValueError("advantage shaping inputs must be finite")
    if not math.isfinite(float(scale)) or scale < 0.0:
        raise ValueError(f"scale must be finite and non-negative, got {scale}")
    if clip_z is not None and (not math.isfinite(float(clip_z)) or clip_z <= 0.0):
        raise ValueError(f"clip_z must be finite and positive when set, got {clip_z}")
    if max_delta_fraction is not None and (
        not math.isfinite(float(max_delta_fraction)) or max_delta_fraction <= 0.0
    ):
        raise ValueError(
            "max_delta_fraction must be finite and positive when set, "
            f"got {max_delta_fraction}"
        )

    response_mask_bool = response_mask.bool()
    response_mask_f = response_mask_bool.to(dtype=advantages.dtype)
    if shaping_mask is None:
        shaping_mask_bool = response_mask_bool
    else:
        if shaping_mask.shape != response_mask.shape:
            raise ValueError(
                f"shaping_mask must match response_mask, got {shaping_mask.shape} vs {response_mask.shape}"
            )
        shaping_mask_bool = shaping_mask.bool()
        if torch.any(shaping_mask_bool & ~response_mask_bool):
            raise ValueError("advantage shaping mask must be a subset of the actual response-token mask")
    shaping_mask_f = shaping_mask_bool.to(dtype=advantages.dtype)

    scores = teacher_evidence_scores.detach().to(dtype=advantages.dtype)
    mask_sum = shaping_mask_f.sum(dim=-1, keepdim=True)
    active = mask_sum > 0
    safe_mask_sum = mask_sum.clamp_min(1.0)
    score_mean = (scores * shaping_mask_f).sum(dim=-1, keepdim=True) / safe_mask_sum
    centered = (scores - score_mean) * shaping_mask_f

    if normalize in (None, "none"):
        z = centered
    elif normalize == "std":
        denom = (centered.square().sum(dim=-1, keepdim=True) / safe_mask_sum).sqrt()
        z = centered / denom.clamp_min(eps)
    elif normalize == "mean_abs":
        denom = centered.abs().sum(dim=-1, keepdim=True) / safe_mask_sum
        z = centered / denom.clamp_min(eps)
    elif normalize == "range":
        masked_max = scores.masked_fill(~shaping_mask_bool, float("-inf")).max(dim=-1, keepdim=True).values
        masked_min = scores.masked_fill(~shaping_mask_bool, float("inf")).min(dim=-1, keepdim=True).values
        denom = (masked_max - masked_min).masked_fill(~active, 1.0)
        z = centered / denom.clamp_min(eps)
    else:
        raise ValueError(f"Unsupported advantage shaping normalize mode: {normalize}")

    z = z.masked_fill(~active, 0.0) * shaping_mask_f
    if clip_z is not None:
        z = z.clamp(min=-clip_z, max=clip_z) * shaping_mask_f
        # Clipping can move the mean. Re-center so conservation remains exact.
        z = (z - (z * shaping_mask_f).sum(dim=-1, keepdim=True) / safe_mask_sum) * shaping_mask_f

    response_lengths = response_mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    response_advantage = (advantages * response_mask_f).sum(dim=-1, keepdim=True) / response_lengths
    # This algorithm redistributes one sequence-level verifier/GRPO advantage.
    # Refuse token-varying advantages rather than silently changing the meaning
    # of another estimator (GAE, RLOO variants, etc.). GRPO broadcasts its
    # scalar group-relative advantage identically over all valid response tokens.
    response_advantage_deviation = (
        (advantages - response_advantage).abs() * response_mask_f
    ).max(dim=-1).values
    if torch.any(response_advantage_deviation > 1e-6):
        raise ValueError(
            "advantage shaping requires a sequence-level advantage broadcast "
            "over every actual response token (the GRPO contract)"
        )
    effective_scale = torch.full_like(response_advantage, float(scale))
    cap_bound = torch.full_like(response_advantage, float("inf"))
    if max_delta_fraction is not None and scale > 0.0:
        # delta / |A| == effective_scale * z. Scaling the entire centered
        # vector preserves zero mass exactly while enforcing the symmetric
        # per-token bound on both positive and negative redistributions.
        z_abs_max = z.abs().masked_fill(~shaping_mask_bool, 0.0).max(
            dim=-1, keepdim=True
        ).values
        cap_bound = torch.where(
            z_abs_max > 0.0,
            float(max_delta_fraction) / z_abs_max.clamp_min(eps),
            torch.full_like(z_abs_max, float("inf")),
        ).masked_fill(~active, 0.0)
        effective_scale = torch.minimum(effective_scale, cap_bound)

    sign_bound = torch.full_like(response_advantage, float("inf"))
    if not allow_token_sign_flip and scale > 0.0:
        z_max = z.masked_fill(~shaping_mask_bool, float("-inf")).max(dim=-1, keepdim=True).values
        z_min = z.masked_fill(~shaping_mask_bool, float("inf")).min(dim=-1, keepdim=True).values
        positive_bound = torch.where(
            z_min < 0.0,
            1.0 / (-z_min).clamp_min(eps),
            torch.full_like(z_min, float("inf")),
        )
        negative_bound = torch.where(
            z_max > 0.0,
            1.0 / z_max.clamp_min(eps),
            torch.full_like(z_max, float("inf")),
        )
        sign_bound = torch.where(
            response_advantage > 0.0,
            positive_bound,
            torch.where(response_advantage < 0.0, negative_bound, torch.zeros_like(response_advantage)),
        ).masked_fill(~active, 0.0)
        effective_scale = torch.minimum(effective_scale, sign_bound)

    delta = effective_scale * response_advantage.abs() * z
    # Outside the response/shaping mask, preserve the input exactly. This is
    # stronger than relying on the downstream PPO mask to ignore PAD entries.
    shaped_advantages = torch.where(shaping_mask_bool, advantages + delta, advantages)
    negative_tokens = (response_advantage < 0.0) & shaping_mask_bool
    positive_tokens = (response_advantage > 0.0) & shaping_mask_bool
    if not allow_token_sign_flip:
        # A scale exactly on the analytic sign bound can cross zero by one ULP
        # in float32. Clamp only those selected tokens back to the boundary;
        # the represented-mass correction below accounts for this adjustment.
        shaped_advantages = torch.where(
            positive_tokens,
            shaped_advantages.clamp_min(0.0),
            shaped_advantages,
        )
        shaped_advantages = torch.where(
            negative_tokens,
            shaped_advantages.clamp_max(0.0),
            shaped_advantages,
        )

    # Centering ``z`` makes the redistribution zero-sum algebraically, but a
    # long float32 response can retain a small stored-token residual after the
    # additions above. Measure the actual represented deltas in float64 and
    # remove that residual from the largest-magnitude selected token. Choosing
    # that token makes the correction maximally far from a sign boundary. This
    # is part of the algorithm (and the independent verifier), not a relaxed
    # audit tolerance.
    response_delta_before_correction = (
        (shaped_advantages.double() - advantages.double())
        * response_mask_bool.to(dtype=torch.float64)
    ).sum(dim=-1)
    if max_delta_fraction is None:
        # Without a delta cap, the largest-magnitude shaped token is farthest
        # from the no-sign-flip boundary and is the safest correction target.
        correction_indices = shaped_advantages.abs().masked_fill(
            ~shaping_mask_bool, float("-inf")
        ).argmax(dim=-1, keepdim=True)
    else:
        # With a symmetric delta cap, the largest-magnitude shaped token can
        # itself be sitting on the cap. Choose the token with the most slack in
        # the direction required by the represented-mass correction. This
        # preserves both conservation and the configured cap rather than
        # accepting a small post-correction overshoot.
        current_delta = shaped_advantages.double() - advantages.double()
        cap_abs = (
            response_advantage.abs().double()
            * float(max_delta_fraction)
        ).expand_as(current_delta)
        lower_delta = -cap_abs
        upper_delta = cap_abs
        if not allow_token_sign_flip:
            expanded_advantage = response_advantage.double().expand_as(current_delta)
            lower_delta = torch.where(
                expanded_advantage > 0.0,
                torch.maximum(lower_delta, -expanded_advantage),
                lower_delta,
            )
            upper_delta = torch.where(
                expanded_advantage < 0.0,
                torch.minimum(upper_delta, -expanded_advantage),
                upper_delta,
            )
            zero_advantage = expanded_advantage == 0.0
            lower_delta = lower_delta.masked_fill(zero_advantage, 0.0)
            upper_delta = upper_delta.masked_fill(zero_advantage, 0.0)
        residual_column = response_delta_before_correction.unsqueeze(-1)
        correction_slack = torch.where(
            residual_column >= 0.0,
            current_delta - lower_delta,
            upper_delta - current_delta,
        ).masked_fill(~shaping_mask_bool, float("-inf"))
        correction_indices = correction_slack.argmax(dim=-1, keepdim=True)
        selected_slack = correction_slack.gather(
            dim=-1, index=correction_indices
        ).squeeze(-1)
        insufficient_slack = (
            active.squeeze(-1)
            & (selected_slack + 1e-7 < response_delta_before_correction.abs())
        )
        if torch.any(insufficient_slack):
            raise RuntimeError(
                "No selected response token has enough cap/sign slack for the "
                "float32 conservation correction"
            )
    correction_values = shaped_advantages.gather(dim=-1, index=correction_indices)
    # The residual is accumulated exactly over the represented float32 token
    # values in float64, but the corrected token must itself be stored back in
    # float32.  For a large-magnitude uncapped token, one float32 ULP can be
    # larger than a fixed 1e-6 audit threshold.  Track the *actual arithmetic
    # roundoff bound* from (a) casting the residual to float32 and (b) the
    # float32 subtraction.  This remains a strict conservation check: any
    # residual beyond those two unavoidable rounding operations is an error.
    response_delta_correction = response_delta_before_correction.to(
        dtype=shaped_advantages.dtype
    )
    corrected_values = correction_values - response_delta_correction.unsqueeze(-1)
    residual_cast_roundoff = (
        response_delta_before_correction
        - response_delta_correction.double()
    ).abs()
    correction_subtract_roundoff = (
        corrected_values.double()
        - (
            correction_values.double()
            - response_delta_correction.double().unsqueeze(-1)
        )
    ).abs().squeeze(-1)
    conservation_roundoff_bound = torch.where(
        active.squeeze(-1),
        residual_cast_roundoff + correction_subtract_roundoff,
        torch.zeros_like(response_delta_before_correction),
    )
    corrected_values = torch.where(active, corrected_values, correction_values)
    shaped_advantages = shaped_advantages.scatter(
        dim=-1, index=correction_indices, src=corrected_values
    )

    applied_delta = torch.where(
        shaping_mask_bool,
        shaped_advantages - advantages,
        torch.zeros_like(advantages),
    )
    response_delta_after_correction = (
        (shaped_advantages.double() - advantages.double())
        * response_mask_bool.to(dtype=torch.float64)
    ).sum(dim=-1)
    shaping_delta_after_correction = (
        (shaped_advantages.double() - advantages.double())
        * shaping_mask_bool.to(dtype=torch.float64)
    ).sum(dim=-1)
    conservation_error = shaping_delta_after_correction.abs()
    response_conservation_error = response_delta_after_correction.abs()
    conservation_roundoff_excess = (
        response_conservation_error - conservation_roundoff_bound
    ).clamp_min(0.0)
    outside_delta = (shaped_advantages - advantages).masked_fill(shaping_mask_bool, 0.0)
    pad_delta = (shaped_advantages - advantages).masked_fill(response_mask_bool, 0.0)
    valid_delta = applied_delta[shaping_mask_bool]
    centered_valid = z[shaping_mask_bool]
    valid_nonzero_advantage = shaping_mask_bool & (response_advantage.abs() > eps)
    delta_fraction = torch.zeros_like(applied_delta)
    delta_fraction[valid_nonzero_advantage] = (
        applied_delta[valid_nonzero_advantage].abs()
        / response_advantage.expand_as(applied_delta)[valid_nonzero_advantage].abs()
    )
    negative_to_positive = (shaped_advantages > 0.0) & negative_tokens
    positive_to_negative = (shaped_advantages < 0.0) & positive_tokens
    if not allow_token_sign_flip and (
        torch.any(negative_to_positive) or torch.any(positive_to_negative)
    ):
        raise RuntimeError(
            "the conservation residual correction crossed a verifier-advantage sign boundary"
        )

    def _mean_or_zero(values: torch.Tensor) -> float:
        return values.float().mean().detach().item() if values.numel() else 0.0

    def _max_abs_or_zero(values: torch.Tensor) -> float:
        return values.float().abs().max().detach().item() if values.numel() else 0.0

    metrics = {
        "opsd/advantage_shaping_active_rate": active.float().mean().detach().item(),
        "opsd/advantage_shaping_token_rate": (
            shaping_mask_f.sum() / response_mask_f.sum().clamp_min(1.0)
        ).detach().item(),
        "opsd/advantage_shaping_token_count": shaping_mask_f.sum().detach().item(),
        "opsd/advantage_shaping_response_token_count": response_mask_f.sum().detach().item(),
        "opsd/advantage_shaping_sequence_advantage_deviation_max": _max_abs_or_zero(
            response_advantage_deviation
        ),
        "opsd/advantage_shaping_score_mean": _mean_or_zero(scores[shaping_mask_bool]),
        "opsd/advantage_shaping_centered_mean": _mean_or_zero(centered_valid),
        "opsd/advantage_shaping_centered_abs_max": _max_abs_or_zero(centered_valid),
        "opsd/advantage_shaping_delta_mean": _mean_or_zero(valid_delta),
        "opsd/advantage_shaping_delta_abs_max": _max_abs_or_zero(valid_delta),
        "opsd/advantage_shaping_pre_correction_error_max": _max_abs_or_zero(
            response_delta_before_correction
        ),
        "opsd/advantage_shaping_correction_abs_max": _max_abs_or_zero(
            response_delta_before_correction
        ),
        "opsd/advantage_shaping_effective_scale_mean": (
            effective_scale[active].float().mean().detach().item() if active.any() else 0.0
        ),
        "opsd/advantage_shaping_delta_fraction_abs_max": _max_abs_or_zero(
            delta_fraction[valid_nonzero_advantage]
        ),
        "opsd/advantage_shaping_delta_cap_active_rate": (
            ((cap_bound < float(scale)) & active).float().sum()
            / active.float().sum().clamp_min(1.0)
        ).detach().item() if max_delta_fraction is not None else 0.0,
        "opsd/advantage_shaping_sign_bound_active_rate": (
            ((sign_bound < float(scale)) & active).float().sum()
            / active.float().sum().clamp_min(1.0)
        ).detach().item() if not allow_token_sign_flip else 0.0,
        "opsd/advantage_shaping_max_delta_fraction": (
            float(max_delta_fraction) if max_delta_fraction is not None else -1.0
        ),
        "opsd/advantage_shaping_total_error_max": _max_abs_or_zero(conservation_error),
        "opsd/advantage_shaping_response_total_error_max": _max_abs_or_zero(response_conservation_error),
        "opsd/advantage_shaping_conservation_roundoff_bound_max": _max_abs_or_zero(
            conservation_roundoff_bound
        ),
        "opsd/advantage_shaping_conservation_roundoff_excess_max": _max_abs_or_zero(
            conservation_roundoff_excess
        ),
        "opsd/advantage_shaping_outside_mask_delta_max": _max_abs_or_zero(outside_delta),
        "opsd/advantage_shaping_pad_delta_max": _max_abs_or_zero(pad_delta),
        # Prompt tokens are structurally absent from these response-axis tensors.
        "opsd/advantage_shaping_prompt_token_count": 0.0,
        "opsd/advantage_shaping_pad_token_count": 0.0,
        "opsd/advantage_shaping_neg_to_pos_rate": (
            negative_to_positive.float().sum()
            / negative_tokens.float().sum().clamp_min(1.0)
        ).detach().item(),
        "opsd/advantage_shaping_pos_to_neg_rate": (
            positive_to_negative.float().sum()
            / positive_tokens.float().sum().clamp_min(1.0)
        ).detach().item(),
    }
    return shaped_advantages.detach(), metrics


def select_parameters_for_balance(actor_module: torch.nn.Module, subset: str) -> list[torch.nn.Parameter]:
    named_params = [(name, param) for name, param in actor_module.named_parameters() if param.requires_grad]
    if subset == "all":
        return [param for _, param in named_params]

    if subset == "lm_head":
        selected = [param for name, param in named_params if "lm_head" in name]
        if selected:
            return selected

    if subset == "last_layer":
        patterns = [
            "layers.",
            "model.layers.",
            "decoder.layers.",
            "transformer.h.",
            "h.",
        ]
        best_idx = None
        selected: list[torch.nn.Parameter] = []
        for name, param in named_params:
            matched_idx = None
            for pattern in patterns:
                if pattern not in name:
                    continue
                suffix = name.split(pattern, 1)[1]
                layer_str = suffix.split(".", 1)[0]
                if layer_str.isdigit():
                    matched_idx = int(layer_str)
                    break
            if matched_idx is None:
                continue
            if best_idx is None or matched_idx > best_idx:
                best_idx = matched_idx
                selected = [param]
            elif matched_idx == best_idx:
                selected.append(param)
        if selected:
            return selected

    return [param for _, param in named_params]


def _grad_norm(loss: torch.Tensor, parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    params = list(parameters)
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    norm_sq = None
    for grad in grads:
        if grad is None:
            continue
        term = grad.float().pow(2).sum()
        norm_sq = term if norm_sq is None else norm_sq + term
    if norm_sq is None:
        norm_sq = loss.new_tensor(0.0, dtype=torch.float32)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(norm_sq, op=torch.distributed.ReduceOp.SUM)
    return norm_sq.sqrt()


def balance_branch_losses(
    actor_module: torch.nn.Module,
    distill_loss: torch.Tensor,
    rlvr_loss: torch.Tensor,
    *,
    mix_weight: float,
    balance_mode: str,
    balance_param_subset: str,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return a distillation/RLVR mixture with optional grad-norm balancing."""

    distill_scale, rlvr_scale, metrics = resolve_branch_scales(
        actor_module,
        distill_loss,
        rlvr_loss,
        mix_weight=mix_weight,
        balance_mode=balance_mode,
        balance_param_subset=balance_param_subset,
        eps=eps,
    )
    loss = (1.0 - mix_weight) * distill_scale * distill_loss + mix_weight * rlvr_scale * rlvr_loss
    return loss, metrics


def resolve_branch_scales(
    actor_module: torch.nn.Module,
    distill_loss: torch.Tensor,
    rlvr_loss: torch.Tensor,
    *,
    mix_weight: float,
    balance_mode: str,
    balance_param_subset: str,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Resolve detached per-branch balancing scales for distillation and RLVR."""

    if not 0.0 <= mix_weight <= 1.0:
        raise ValueError(f"mix_weight must be in [0, 1], got {mix_weight}")

    if balance_mode == "none" or mix_weight in (0.0, 1.0):
        one = distill_loss.new_tensor(1.0)
        return one, one, {}

    if balance_mode != "grad_norm":
        raise ValueError(f"Unsupported balance_mode: {balance_mode}")

    params = select_parameters_for_balance(actor_module, balance_param_subset)
    distill_grad_norm = _grad_norm(distill_loss, params)
    rlvr_grad_norm = _grad_norm(rlvr_loss, params)
    return resolve_branch_scales_from_grad_norms(
        mix_weight=mix_weight,
        distill_grad_norm=distill_grad_norm,
        rlvr_grad_norm=rlvr_grad_norm,
        eps=eps,
    )


def resolve_branch_scales_from_grad_norms(
    *,
    mix_weight: float,
    distill_grad_norm: torch.Tensor,
    rlvr_grad_norm: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Resolve detached per-branch balancing scales from externally measured grad norms."""

    fallback = bool(
        (not torch.isfinite(distill_grad_norm).item())
        or (not torch.isfinite(rlvr_grad_norm).item())
        or distill_grad_norm.detach().item() <= eps
        or rlvr_grad_norm.detach().item() <= eps
    )
    distill_scale, rlvr_scale = _compute_branch_scales_from_grad_norms(
        distill_grad_norm=distill_grad_norm,
        rlvr_grad_norm=rlvr_grad_norm,
        eps=eps,
    )
    metrics = {
        "opsd/distill_grad_norm": distill_grad_norm.detach().item(),
        "opsd/rlvr_grad_norm": rlvr_grad_norm.detach().item(),
        "opsd/distill_scale": distill_scale.detach().item(),
        "opsd/rlvr_scale": rlvr_scale.detach().item(),
        "opsd/grad_norm_fallback": float(fallback),
    }
    return distill_scale, rlvr_scale, metrics


def _compute_branch_scales_from_grad_norms(
    *,
    distill_grad_norm: torch.Tensor,
    rlvr_grad_norm: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        not torch.isfinite(distill_grad_norm).item()
        or not torch.isfinite(rlvr_grad_norm).item()
        or distill_grad_norm.detach().item() <= eps
        or rlvr_grad_norm.detach().item() <= eps
    ):
        one = distill_grad_norm.new_tensor(1.0)
        return one, one

    target_norm = torch.sqrt(distill_grad_norm * rlvr_grad_norm)

    distill_scale = (target_norm / (distill_grad_norm + eps)).detach()
    rlvr_scale = (target_norm / (rlvr_grad_norm + eps)).detach()
    return distill_scale, rlvr_scale


def combine_branch_losses_from_grad_norms(
    distill_loss: torch.Tensor,
    rlvr_loss: torch.Tensor,
    *,
    mix_weight: float,
    distill_grad_norm: torch.Tensor,
    rlvr_grad_norm: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine distillation and RLVR losses from externally measured branch norms."""

    distill_scale, rlvr_scale, metrics = resolve_branch_scales_from_grad_norms(
        mix_weight=mix_weight,
        distill_grad_norm=distill_grad_norm,
        rlvr_grad_norm=rlvr_grad_norm,
        eps=eps,
    )
    loss = (1.0 - mix_weight) * distill_scale * distill_loss + mix_weight * rlvr_scale * rlvr_loss
    return loss, metrics


def aggregate_token_loss(
    token_loss: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    loss_agg_mode: str,
    global_batch_info: dict[str, Any],
) -> torch.Tensor:
    if response_mask.sum().item() <= 0:
        # SDPO-style distillation may legitimately have no eligible tokens in a
        # microbatch. Return a graph-connected zero instead of letting agg_loss
        # divide by zero and produce NaN. Sanitize before the zero reduction so
        # masked-out NaN/Inf sentinels cannot survive as ``nonfinite * 0``.
        finite_token_loss = torch.where(
            torch.isfinite(token_loss), token_loss, torch.zeros_like(token_loss)
        )
        return finite_token_loss.sum() * 0.0

    return agg_loss(
        loss_mat=token_loss,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        **global_batch_info,
    )
