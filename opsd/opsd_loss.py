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
    """Compute token-level generalized divergence on union-top-k support plus one tail bucket.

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
    """Tokenwise score-function surrogate for sampled reverse KL.

    A literal sampled reverse-KL value ``log p_student(y) - log p_teacher(y)``
    is not a good direct optimization loss when treating sampled tokens as
    fixed data. This surrogate yields the right first-order direction on the
    sampled student tokens while stopping gradient through the teacher branch.
    """

    reverse_kl_estimate = compute_sampled_reverse_kl_token_estimate(student_log_probs, teacher_log_probs).detach()
    return -((reverse_kl_estimate + 1.0) * student_log_probs)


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

    log_ratio = teacher_old_log_probs - student_behavior_log_probs
    safe_log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
    if mode == "token":
        weights = torch.exp(safe_log_ratio)
    elif mode == "sequence":
        seq_log_ratio = (safe_log_ratio * response_mask).sum(dim=-1, keepdim=True)
        seq_log_ratio = torch.clamp(seq_log_ratio, min=-20.0, max=20.0)
        weights = torch.exp(seq_log_ratio).expand_as(safe_log_ratio)
    else:
        raise ValueError(f"Unsupported teacher IS mode: {mode}")

    weights = weights * response_mask
    unclipped_mean = (weights * response_mask).sum() / response_mask.sum().clamp_min(1.0)
    weights = weights.clamp(max=clip).detach()
    metrics = {
        "opsd/is_weight_mean": unclipped_mean.item(),
        "opsd/is_weight_max": weights.max().item(),
        "opsd/is_weight_min": weights.min().item(),
    }
    return weights, metrics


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
        return loss.new_tensor(0.0)
    return norm_sq.sqrt()


def balance_branch_losses(
    actor_module: torch.nn.Module,
    jsd_loss: torch.Tensor,
    rlvr_loss: torch.Tensor,
    *,
    mix_weight: float,
    balance_mode: str,
    balance_param_subset: str,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return a convex combination of JSD and RLVR losses with optional grad-norm balancing."""

    jsd_scale, rlvr_scale, metrics = resolve_branch_scales(
        actor_module,
        jsd_loss,
        rlvr_loss,
        mix_weight=mix_weight,
        balance_mode=balance_mode,
        balance_param_subset=balance_param_subset,
        eps=eps,
    )
    loss = (1.0 - mix_weight) * jsd_scale * jsd_loss + mix_weight * rlvr_scale * rlvr_loss
    return loss, metrics


def resolve_branch_scales(
    actor_module: torch.nn.Module,
    jsd_loss: torch.Tensor,
    rlvr_loss: torch.Tensor,
    *,
    mix_weight: float,
    balance_mode: str,
    balance_param_subset: str,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Resolve detached per-branch balancing scales for JSD and RLVR losses."""

    if not 0.0 <= mix_weight <= 1.0:
        raise ValueError(f"mix_weight must be in [0, 1], got {mix_weight}")

    if balance_mode == "none" or mix_weight in (0.0, 1.0):
        one = jsd_loss.new_tensor(1.0)
        return one, one, {}

    if balance_mode != "grad_norm":
        raise ValueError(f"Unsupported balance_mode: {balance_mode}")

    params = select_parameters_for_balance(actor_module, balance_param_subset)
    jsd_grad_norm = _grad_norm(jsd_loss, params)
    rlvr_grad_norm = _grad_norm(rlvr_loss, params)
    return resolve_branch_scales_from_grad_norms(
        mix_weight=mix_weight,
        jsd_grad_norm=jsd_grad_norm,
        rlvr_grad_norm=rlvr_grad_norm,
        eps=eps,
    )


def resolve_branch_scales_from_grad_norms(
    *,
    mix_weight: float,
    jsd_grad_norm: torch.Tensor,
    rlvr_grad_norm: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Resolve detached per-branch balancing scales from externally measured grad norms."""

    jsd_scale, rlvr_scale = _compute_branch_scales_from_grad_norms(
        jsd_grad_norm=jsd_grad_norm,
        rlvr_grad_norm=rlvr_grad_norm,
        eps=eps,
    )
    metrics = {
        "opsd/jsd_grad_norm": jsd_grad_norm.detach().item(),
        "opsd/rlvr_grad_norm": rlvr_grad_norm.detach().item(),
        "opsd/jsd_scale": jsd_scale.detach().item(),
        "opsd/rlvr_scale": rlvr_scale.detach().item(),
    }
    return jsd_scale, rlvr_scale, metrics


def _compute_branch_scales_from_grad_norms(
    *,
    jsd_grad_norm: torch.Tensor,
    rlvr_grad_norm: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_norm = torch.sqrt((jsd_grad_norm + eps) * (rlvr_grad_norm + eps))

    jsd_scale = (target_norm / (jsd_grad_norm + eps)).detach()
    rlvr_scale = (target_norm / (rlvr_grad_norm + eps)).detach()
    return jsd_scale, rlvr_scale


def combine_branch_losses_from_grad_norms(
    jsd_loss: torch.Tensor,
    rlvr_loss: torch.Tensor,
    *,
    mix_weight: float,
    jsd_grad_norm: torch.Tensor,
    rlvr_grad_norm: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine JSD and RLVR losses from externally measured branch grad norms."""

    jsd_scale, rlvr_scale, metrics = resolve_branch_scales_from_grad_norms(
        mix_weight=mix_weight,
        jsd_grad_norm=jsd_grad_norm,
        rlvr_grad_norm=rlvr_grad_norm,
        eps=eps,
    )
    loss = (1.0 - mix_weight) * jsd_scale * jsd_loss + mix_weight * rlvr_scale * rlvr_loss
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
        # divide by zero and produce NaN.
        return token_loss.sum() * 0.0

    return agg_loss(
        loss_mat=token_loss,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        **global_batch_info,
    )
