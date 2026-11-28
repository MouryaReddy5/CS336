"""GRPO helpers (assignment sections 6-7).

Signatures follow the assignment's adapters. Shapes: B = rollout batch
(n_prompts x group_size), T = padded sequence length.
"""

from __future__ import annotations

from typing import Callable, Literal

import torch

from alignment.sft import masked_normalize

LossType = Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"]


def compute_group_normalized_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Score each rollout and turn rewards into group-relative advantages.

    Rollouts come in contiguous groups of ``group_size`` answers to the same
    prompt. Within a group,

        A_i = r_i - mean(r)                          (normalize_by_std=False)
        A_i = (r_i - mean(r)) / (std(r) + eps)       (normalize_by_std=True)

    The group mean is the baseline: it is computed from samples of the same
    prompt, so it needs no learned value function. ``std`` is the unbiased
    sample std (Bessel's correction), as ``torch.std`` computes it by default
    and as the course reference does. A group whose rollouts all got the same
    reward has every A_i = 0 and contributes no gradient.

    Returns (advantages (B,), raw_rewards (B,), metadata).
    """
    assert len(rollout_responses) == len(repeated_ground_truths)
    assert len(rollout_responses) % group_size == 0
    scores = [reward_fn(r, gt) for r, gt in zip(rollout_responses, repeated_ground_truths)]
    raw = torch.tensor([s["reward"] for s in scores], dtype=torch.float32)
    grouped = raw.view(-1, group_size)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    if normalize_by_std:
        std = grouped.std(dim=1, keepdim=True)
        advantages = centered / (std + advantage_eps)
    else:
        advantages = centered
    metadata = {
        "reward_mean": raw.mean().item(),
        "reward_std": raw.std().item() if raw.numel() > 1 else 0.0,
        "format_reward_mean": sum(s["format_reward"] for s in scores) / len(scores),
        "answer_reward_mean": sum(s["answer_reward"] for s in scores) / len(scores),
        # Fraction of groups with any spread in reward, i.e. groups that give a learning signal.
        "frac_groups_with_signal": (grouped.max(dim=1).values > grouped.min(dim=1).values).float().mean().item(),
    }
    return advantages.flatten(), raw, metadata


def compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor, policy_log_probs: torch.Tensor
) -> torch.Tensor:
    """Per-token REINFORCE loss -A * log pi(o_t), shapes (B, 1) and (B, T) -> (B, T).

    Its gradient is -A * grad log pi, the policy-gradient estimator. A is a
    constant here (it must not carry gradient).
    """
    return -raw_rewards_or_advantages * policy_log_probs


def compute_grpo_clip_loss(
    advantages: torch.Tensor, policy_log_probs: torch.Tensor, old_log_probs: torch.Tensor, cliprange: float
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-token PPO-style clipped surrogate loss, (B, 1), (B, T), (B, T) -> (B, T).

        ratio = pi_theta(o_t) / pi_old(o_t) = exp(log_probs - old_log_probs)
        loss  = -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)

    Taking the min makes the objective pessimistic: once the ratio has moved
    past 1 +/- eps in the direction the advantage favours, the clipped term is
    the smaller one and is constant in theta, so that token stops pushing the
    policy further from pi_old. Moves in the unfavoured direction are not
    clipped. ``metadata["clipped"]`` marks tokens where the clipped term was
    strictly smaller, i.e. where clipping removed the gradient.
    """
    ratio = torch.exp(policy_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange) * advantages
    loss = -torch.minimum(unclipped, clipped)
    return loss, {"clipped": (clipped < unclipped), "ratio": ratio.detach()}


def compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: LossType,
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dispatch to one of the three per-token losses, each (B, T)."""
    if loss_type == "no_baseline":
        assert raw_rewards is not None
        return compute_naive_policy_gradient_loss(raw_rewards, policy_log_probs), {}
    if loss_type == "reinforce_with_baseline":
        assert advantages is not None
        return compute_naive_policy_gradient_loss(advantages, policy_log_probs), {}
    if loss_type == "grpo_clip":
        assert advantages is not None and old_log_probs is not None and cliprange is not None
        return compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
    raise ValueError(f"unknown loss_type {loss_type!r}")


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Mean of ``tensor`` over positions where ``mask`` is True (all elements if dim is None).

    A row with no True entries gives 0/0 = NaN, which is the honest answer;
    callers only pass rows that have at least one response token.
    """
    mask = mask.bool()
    masked = torch.where(mask, tensor, torch.zeros_like(tensor))
    if dim is None:
        return masked.sum() / mask.sum()
    return masked.sum(dim=dim) / mask.sum(dim=dim)


def grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: LossType,
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    length_normalization: Literal["masked_mean", "masked_normalize"] = "masked_mean",
    normalize_constant: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Policy-gradient loss for one microbatch, then backward.

    Per-token losses are averaged over each response's own tokens
    (``masked_mean``, the GRPO default), then over the microbatch, then divided
    by ``gradient_accumulation_steps``. With ``masked_normalize`` the sum over
    tokens is divided by a fixed ``normalize_constant`` instead (the "Dr. GRPO"
    variant), so long responses are not down-weighted per token.
    """
    per_token, meta = compute_policy_gradient_loss(
        policy_log_probs, loss_type, raw_rewards, advantages, old_log_probs, cliprange
    )
    if length_normalization == "masked_mean":
        per_example = masked_mean(per_token, response_mask, dim=-1)
    elif length_normalization == "masked_normalize":
        assert normalize_constant is not None
        per_example = masked_normalize(per_token, response_mask, normalize_constant, dim=-1)
    else:
        raise ValueError(length_normalization)
    loss = per_example.mean() / gradient_accumulation_steps
    loss.backward()

    metadata = {}
    if "clipped" in meta:
        metadata["clip_fraction"] = masked_mean(meta["clipped"].float(), response_mask).detach()
        metadata["ratio_mean"] = masked_mean(meta["ratio"], response_mask).detach()
    return loss.detach(), metadata


def token_budget_microbatches(indices: list[int], lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Split ``indices`` into microbatches whose padded size (rows x longest row) fits ``max_tokens``.

    Indices are first sorted by length so that similar lengths share a
    microbatch, which wastes little compute on padding. This changes only
    how the work is split, not the gradient, as long as each microbatch loss
    is scaled by len(microbatch) / batch_size (see scripts/alignment_train_grpo.py).
    """
    order = sorted(indices, key=lambda i: lengths[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * max(lengths[j] for j in cur + [i]) > max_tokens:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches
