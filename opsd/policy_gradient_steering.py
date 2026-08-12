"""Pure arithmetic for policy-gradient activation steering.

The production worker constructs the actual activation probes because it owns
the model and packed-sequence layout.  This module keeps the behavioral
objective small, deterministic, and independently testable.
"""

from __future__ import annotations

from typing import Any

import torch


def sequence_balanced_policy_gradient_objective(
    *,
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    constant_advantage_atol: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Return ``sum_i A_i * mean_t(log p_i,t)`` over actual responses.

    The sum, rather than mean, is returned so independently processed
    microbatches and data-parallel ranks can add exact sufficient statistics.
    Dividing the resulting activation gradient by the global rollout count
    changes only its raw magnitude and not its unit-L2 direction.
    """

    if log_probs.ndim != 2:
        raise ValueError(
            f"policy-gradient steering expects rank-2 log_probs, got {log_probs.shape}"
        )
    if log_probs.shape != advantages.shape or log_probs.shape != response_mask.shape:
        raise ValueError(
            "policy-gradient steering requires matching log_probs, advantages, and "
            f"response_mask shapes, got {log_probs.shape}, {advantages.shape}, "
            f"and {response_mask.shape}"
        )

    valid = response_mask.bool()
    lengths = valid.sum(dim=-1)
    if torch.any(lengths <= 0):
        raise ValueError(
            "policy-gradient steering requires at least one actual response token per rollout"
        )
    if not torch.isfinite(log_probs[valid]).all():
        raise ValueError(
            "policy-gradient steering log_probs are non-finite on actual response tokens"
        )
    if not torch.isfinite(advantages[valid]).all():
        raise ValueError(
            "policy-gradient steering advantages are non-finite on actual response tokens"
        )

    # Select before reducing.  A NaN/Inf sentinel on PAD must not enter through
    # IEEE ``nonfinite * 0`` arithmetic.
    masked_log_probs = torch.where(valid, log_probs, torch.zeros_like(log_probs))
    masked_advantages = torch.where(valid, advantages, torch.zeros_like(advantages))
    lengths_f = lengths.to(dtype=torch.float32)
    sequence_logprob_means = masked_log_probs.float().sum(dim=-1) / lengths_f
    sequence_advantages = masked_advantages.float().sum(dim=-1) / lengths_f
    advantage_deviation = torch.where(
        valid,
        (advantages.float() - sequence_advantages.unsqueeze(-1)).abs(),
        torch.zeros_like(advantages, dtype=torch.float32),
    )
    max_advantage_deviation = advantage_deviation.max()
    if max_advantage_deviation.item() > float(constant_advantage_atol):
        raise ValueError(
            "policy-gradient steering requires one GRPO advantage per rollout; "
            f"maximum response-token deviation was {max_advantage_deviation.item():.9g}"
        )

    detached_advantages = sequence_advantages.detach()
    terms = detached_advantages * sequence_logprob_means
    objective_sum = terms.sum()
    return objective_sum, {
        "sequence_logprob_means": sequence_logprob_means.detach(),
        "sequence_advantages": detached_advantages,
        "sequence_terms": terms.detach(),
        "response_lengths": lengths.detach(),
        "rollout_count": int(log_probs.size(0)),
        "nonzero_advantage_count": int((detached_advantages.abs() > 0).sum().item()),
        "response_token_count": int(lengths.sum().item()),
        "max_advantage_deviation": float(max_advantage_deviation.item()),
    }
