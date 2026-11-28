"""FlashAttention-2 in tiled pure PyTorch (Dao, 2023: Algorithm 1 forward, Algorithm 2 backward).

This version exists to make the algorithm readable and testable. The loops over tiles are
Python loops, so it is slow; `systems/flash_metal.py` runs the same algorithm as GPU kernels.

Notation (shapes after flattening leading batch dims into one dimension B):
    Q: (B, Nq, d)   K, V: (B, Nk, d)   O: (B, Nq, d)   L: (B, Nq)
    S = Q K^T / sqrt(d),  P = softmax(S) row-wise,  O = P V,  L = logsumexp(S) row-wise.

Why this saves memory: standard attention stores S and P, which are Nq x Nk per head. Here the
forward pass only ever holds one (Bq x Bk) tile of S at a time and keeps a running max `m` and
running denominator `l` per query row ("online softmax"). For the backward pass we save only
O and L (O(N d) memory, not O(N^2)); any tile of P can be recomputed exactly as
exp(S_tile - L), because L already contains both the max and the log of the denominator.

Causal masking uses the top-left convention (query i sees keys 0..i), matching
F.scaled_dot_product_attention(is_causal=True). Tiles that lie entirely above the diagonal are
skipped instead of being computed and masked, which roughly halves the work.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _tiles(n: int, size: int):
    """(start, end) pairs covering range(n) in chunks of `size`; the last one may be shorter."""
    return [(s, min(s + size, n)) for s in range(0, n, size)]


def _mask_tile(s: Tensor, q0: int, q1: int, k0: int, k1: int) -> Tensor:
    """Set S[i, j] = -inf where key j is in the future of query i, for the tile rows q0:q1
    and columns k0:k1. Only called for tiles that straddle the diagonal."""
    qi = torch.arange(q0, q1, device=s.device)[:, None]
    kj = torch.arange(k0, k1, device=s.device)[None, :]
    return s.masked_fill(kj > qi, float("-inf"))


def flash_forward(q: Tensor, k: Tensor, v: Tensor, is_causal: bool, bq: int, bk: int) -> tuple[Tensor, Tensor]:
    """Algorithm 1. Returns O (in q's dtype) and L (float32). Inputs are (B, N, d)."""
    B, Nq, d = q.shape
    Nk = k.shape[1]
    scale = 1.0 / math.sqrt(d)
    o = torch.empty(B, Nq, d, device=q.device, dtype=q.dtype)
    lse = torch.empty(B, Nq, device=q.device, dtype=torch.float32)

    for q0, q1 in _tiles(Nq, bq):
        qi = q[:, q0:q1].float()
        # Running statistics for this block of query rows. Accumulate in float32 whatever the
        # input dtype: the sums run over up to Nk terms.
        m = torch.full((B, q1 - q0), float("-inf"), device=q.device)
        l = torch.zeros(B, q1 - q0, device=q.device)
        acc = torch.zeros(B, q1 - q0, d, device=q.device)
        for k0, k1 in _tiles(Nk, bk):
            if is_causal and k0 > q1 - 1:
                break  # this key tile and all later ones are in the future of every query here
            s = qi @ k[:, k0:k1].float().transpose(1, 2) * scale  # (B, bq, bk)
            if is_causal and k1 - 1 > q0:
                s = _mask_tile(s, q0, q1, k0, k1)
            # Online softmax. m_new is finite for every row: key 0 is always visible, and the
            # first tile containing it is processed first, so no row ever sees only -inf.
            m_new = torch.maximum(m, s.amax(dim=-1))
            p = torch.exp(s - m_new[..., None])
            correction = torch.exp(m - m_new)  # rescales what was summed under the old max
            l = correction * l + p.sum(dim=-1)
            acc = correction[..., None] * acc + p @ v[:, k0:k1].float()
            m = m_new
        o[:, q0:q1] = (acc / l[..., None]).to(q.dtype)
        lse[:, q0:q1] = m + torch.log(l)
    return o, lse


def flash_backward(q: Tensor, k: Tensor, v: Tensor, o: Tensor, lse: Tensor, do: Tensor,
                   is_causal: bool, bq: int, bk: int) -> tuple[Tensor, Tensor, Tensor]:
    """Algorithm 2. Recomputes each tile of P from L instead of loading a stored P.

    With dS = P * (dP - D) and D_i = sum_j P_ij dP_ij = sum_c dO_ic O_ic (the identity that
    lets D be computed from O and dO without any N x N tensor):
        dV = P^T dO,   dP = dO V^T,   dQ = dS K / sqrt(d),   dK = dS^T Q / sqrt(d).
    The outer loop is over key tiles so dK and dV for a tile are finished in one pass; dQ is
    accumulated across key tiles (the GPU version uses a separate pass for it).
    """
    B, Nq, d = q.shape
    Nk = k.shape[1]
    scale = 1.0 / math.sqrt(d)
    qf, kf, vf, dof = q.float(), k.float(), v.float(), do.float()
    D = (dof * o.float()).sum(dim=-1)  # (B, Nq)
    dq = torch.zeros(B, Nq, d, device=q.device)
    dk = torch.zeros(B, Nk, d, device=q.device)
    dv = torch.zeros(B, Nk, d, device=q.device)

    for k0, k1 in _tiles(Nk, bk):
        kj, vj = kf[:, k0:k1], vf[:, k0:k1]
        dk_j = torch.zeros(B, k1 - k0, d, device=q.device)
        dv_j = torch.zeros(B, k1 - k0, d, device=q.device)
        for q0, q1 in _tiles(Nq, bq):
            if is_causal and q1 - 1 < k0:
                continue  # every query in this tile is before every key in the key tile
            qi, doi = qf[:, q0:q1], dof[:, q0:q1]
            s = qi @ kj.transpose(1, 2) * scale
            if is_causal and k1 - 1 > q0:
                s = _mask_tile(s, q0, q1, k0, k1)
            p = torch.exp(s - lse[:, q0:q1, None])  # exact softmax probabilities; masked -> 0
            dv_j += p.transpose(1, 2) @ doi
            dp = doi @ vj.transpose(1, 2)
            ds = p * (dp - D[:, q0:q1, None])
            dq[:, q0:q1] += ds @ kj * scale
            dk_j += ds.transpose(1, 2) @ qi * scale
        dk[:, k0:k1] = dk_j
        dv[:, k0:k1] = dv_j
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


class FlashAttention2(torch.autograd.Function):
    """autograd wrapper: saves only Q, K, V, O and L (no N x N tensors) for the backward pass.

    Accepts (..., N, d) inputs; leading dims (batch, heads) are flattened into one.
    """

    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, v: Tensor, is_causal: bool = False, bq: int = 64, bk: int = 64):
        lead = q.shape[:-2]
        q3, k3, v3 = (t.reshape(-1, t.shape[-2], t.shape[-1]) for t in (q, k, v))
        o, lse = flash_forward(q3, k3, v3, is_causal, bq, bk)
        ctx.save_for_backward(q3, k3, v3, o, lse)
        ctx.is_causal, ctx.bq, ctx.bk, ctx.lead = is_causal, bq, bk, lead
        ctx.mark_non_differentiable(lse)
        return o.reshape(*lead, *o.shape[-2:]), lse.reshape(*lead, lse.shape[-1])

    @staticmethod
    def backward(ctx, do: Tensor, _dlse):
        q, k, v, o, lse = ctx.saved_tensors
        do3 = do.reshape(o.shape)
        dq, dk, dv = flash_backward(q, k, v, o, lse, do3, ctx.is_causal, ctx.bq, ctx.bk)
        lead = ctx.lead
        return (dq.reshape(*lead, *dq.shape[-2:]), dk.reshape(*lead, *dk.shape[-2:]),
                dv.reshape(*lead, *dv.shape[-2:]), None, None, None)


def flash_attention_torch(q: Tensor, k: Tensor, v: Tensor, is_causal: bool = False,
                          bq: int = 64, bk: int = 64) -> Tensor:
    """Attention output only (the logsumexp is an internal detail of the backward pass)."""
    return FlashAttention2.apply(q, k, v, is_causal, bq, bk)[0]
