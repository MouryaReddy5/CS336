"""Reference ("naive") attention, the baseline every other implementation is compared to.

It materializes the full (N_q, N_k) score and probability matrices, so its memory grows
quadratically with sequence length. That is the cost FlashAttention removes.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def causal_mask(n_q: int, n_k: int, device) -> Tensor:
    """Boolean (n_q, n_k) mask, True = may attend. Query i sees keys 0..i (top-left aligned),
    the same convention as F.scaled_dot_product_attention(is_causal=True)."""
    return torch.ones(n_q, n_k, dtype=torch.bool, device=device).tril()


def naive_attention(q: Tensor, k: Tensor, v: Tensor, is_causal: bool = False) -> Tensor:
    """softmax(q k^T / sqrt(d)) v for inputs shaped (..., N, d).

    Written with plain tensor ops (no fused kernels) so that it is an honest baseline: the
    scores and the softmax output are separate N x N tensors, and autograd keeps them for the
    backward pass.
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if is_causal:
        scores = scores.masked_fill(~causal_mask(q.shape[-2], k.shape[-2], q.device), float("-inf"))
    scores = scores - scores.amax(dim=-1, keepdim=True)
    p = scores.exp()
    p = p / p.sum(dim=-1, keepdim=True)
    return p @ v
