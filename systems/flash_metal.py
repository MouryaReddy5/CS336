"""FlashAttention-2 forward and backward as Metal compute kernels (Apple-silicon GPU).

The course writes these kernels in Triton, which needs an NVIDIA GPU. On a Mac the equivalent
is a Metal Shading Language kernel; PyTorch (>= 2.6) can compile one at runtime with
`torch.mps.compile_shader` and launch it on MPS tensors, which is what this module does.
The algorithm is the same as `systems/flash_attention.py`; only the execution model differs.

Execution model (one "program" in Triton terms = one Metal threadgroup):

  forward    grid = (query tiles, batch*heads). A threadgroup handles BQ query rows of one
             (batch, head). Each row is owned by TPR adjacent threads ("threads per row");
             each of those holds d/TPR of the row's q vector and output accumulator in
             registers, and dot products are finished with simd_shuffle_xor reductions.
             The threads cooperatively copy a tile of BK keys and values into threadgroup
             (on-chip) memory; then every row is scored against all BK keys and folded into
             a running max m and denominator l (online softmax).
  backward   two kernels, as in FA2, so no atomics are needed:
             dK/dV: rows are *key* rows; loop over tiles of queries, dO, L and D;
             dQ:    rows are *query* rows; loop over tiles of keys and values.
             Each kernel recomputes P = exp(S - L) for the tile it needs.

Why TPR > 1: with one thread per row, a thread in the dK/dV kernel holds k, v, dk and dv
(4 d floats = 256 registers at d = 64). That exceeds the register budget, which spills and
cuts the number of threads the GPU can keep in flight. Splitting each row over 4 threads
cuts that to 64 floats per thread and gives the GPU 4x more threads to hide latency, at the
cost of two shuffles per dot product.

Scores are kept in base-2 units (q is pre-multiplied by log2(e)/sqrt(d)) so the inner loops
use exp2, which the hardware implements natively. L is stored in natural-log units so that
it means the same thing as in the PyTorch version.

Limitations (deliberate, to keep the kernels readable): float32 only, head dim a multiple of
4 * TPR and at most 128, inputs are made contiguous. Products are scalar float4 FMAs, not the
`simdgroup_matrix` hardware path that Apple's own fused attention uses.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor

# Kernel bodies. Compile-time sizes (D, BQ, BK, BQ2, TPR) are prepended as #defines by
# _library(), so the loops below have constant trip counts and the compiler can unroll them
# and keep the per-thread arrays in registers.
_KERNELS = r"""
#include <metal_stdlib>
using namespace metal;

#define D4   (D / 4)        // a row is D4 float4 vectors
#define DT4  (D4 / TPR)     // float4 vectors of a row owned by one thread

// Thread `sub` (0..TPR-1) of a row owns float4 elements sub, sub+TPR, sub+2*TPR, ...
// Interleaving means the TPR threads of a row read adjacent float4s, so loads coalesce.
#define COL(cc) (sub + (cc) * TPR)

// Full dot product of a row split across the TPR threads that own it. `a` is the thread's
// register slice, `b` points at the start of a full row (device or threadgroup memory).
#define ROW_DOT(a, b, out) do {                                           \
    float4 _t = float4(0.0f);                                             \
    for (int _cc = 0; _cc < DT4; ++_cc) _t = fma(a[_cc], (b)[COL(_cc)], _t); \
    out = _t.x + _t.y + _t.z + _t.w;                                      \
    for (ushort _o = 1; _o < TPR; _o <<= 1) out += simd_shuffle_xor(out, _o); \
} while (0)

// ---------------------------------------------------------------------------------------
// Forward. Threadgroup = BQ rows x TPR threads, BQ query rows of one (batch, head).
// ---------------------------------------------------------------------------------------
kernel void fa2_forward(
    device const float4* Q      [[buffer(0)]],
    device const float4* K      [[buffer(1)]],
    device const float4* V      [[buffer(2)]],
    device float4*       O      [[buffer(3)]],
    device float*        L      [[buffer(4)]],
    constant long&       Nq     [[buffer(5)]],
    constant long&       Nk     [[buffer(6)]],
    constant float&      scale  [[buffer(7)]],
    constant long&       causal [[buffer(8)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 Ks[BK * D4];
    threadgroup float4 Vs[BK * D4];

    const uint sub = tid % TPR;
    const long b = tg.y;
    const long q_start = long(tg.x) * BQ;
    const long row = q_start + tid / TPR;
    const bool valid = row < Nq;

    const float qscale = scale * M_LOG2E_F;      // scores come out in log2 units
    float4 q[DT4], acc[DT4];
    for (int cc = 0; cc < DT4; ++cc) {
        q[cc] = valid ? Q[(b * Nq + row) * D4 + COL(cc)] * qscale : float4(0.0f);
        acc[cc] = float4(0.0f);
    }
    float m = -INFINITY;   // running row max (log2 units)
    float l = 0.0f;        // running softmax denominator, relative to m

    // Causal: no query in this threadgroup can see a key at or beyond q_start + BQ, so those
    // key tiles are never loaded ("skip fully masked tiles").
    const long k_end = causal ? min(Nk, q_start + BQ) : Nk;

    for (long k0 = 0; k0 < k_end; k0 += BK) {
        for (uint idx = tid; idx < BK * D4; idx += BQ * TPR) {
            const bool ok = k0 + idx / D4 < Nk;
            Ks[idx] = ok ? K[(b * Nk + k0) * D4 + idx] : float4(0.0f);
            Vs[idx] = ok ? V[(b * Nk + k0) * D4 + idx] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Number of keys of this tile the row may see. The loops run to the constant BK and
        // test j < n, so they unroll and s[] stays in registers. (Every thread runs the same
        // trip count, which simd_shuffle_xor requires.)
        long n = min(long(BK), Nk - k0);
        if (causal) n = clamp(row - k0 + 1, 0L, n);

        float s[BK];
        float m_tile = -INFINITY;
        for (int j = 0; j < BK; ++j) {
            float t; ROW_DOT(q, (&Ks[j * D4]), t);
            s[j] = j < n ? t : -INFINITY;
            m_tile = max(m_tile, s[j]);
        }
        if (n > 0) {
            const float m_new = max(m, m_tile);
            const float corr = exp2(m - m_new);   // rescale earlier partial sums to the new max
            l *= corr;
            for (int cc = 0; cc < DT4; ++cc) acc[cc] *= corr;
            for (int j = 0; j < BK; ++j) {
                const float p = exp2(s[j] - m_new);   // exactly 0 for masked / padded keys
                l += p;
                for (int cc = 0; cc < DT4; ++cc) acc[cc] = fma(p, Vs[j * D4 + COL(cc)], acc[cc]);
            }
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // before the next tile overwrites Ks/Vs
    }

    if (valid) {
        const float inv_l = 1.0f / l;
        for (int cc = 0; cc < DT4; ++cc) O[(b * Nq + row) * D4 + COL(cc)] = acc[cc] * inv_l;
        if (sub == 0) L[b * Nq + row] = (m + log2(l)) * M_LN2_F;   // natural-log logsumexp
    }
}

// ---------------------------------------------------------------------------------------
// Backward, pass 1: dK and dV. Threadgroup = BK key rows x TPR threads.
//   p = exp(s - L_i),  dV_j += p dO_i,  dP = dO_i . v_j,  dS = p (dP - D_i),  dK_j += dS q_i
// ---------------------------------------------------------------------------------------
kernel void fa2_backward_dkdv(
    device const float4* Q      [[buffer(0)]],
    device const float4* K      [[buffer(1)]],
    device const float4* V      [[buffer(2)]],
    device const float4* dO     [[buffer(3)]],
    device const float*  L      [[buffer(4)]],
    device const float*  Dv     [[buffer(5)]],
    device float4*       dK     [[buffer(6)]],
    device float4*       dV     [[buffer(7)]],
    constant long&       Nq     [[buffer(8)]],
    constant long&       Nk     [[buffer(9)]],
    constant float&      scale  [[buffer(10)]],
    constant long&       causal [[buffer(11)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 Qs[BQ2 * D4];
    threadgroup float4 dOs[BQ2 * D4];
    threadgroup float  Ls[BQ2];
    threadgroup float  Ds[BQ2];

    const uint sub = tid % TPR;
    const long b = tg.y;
    const long k_start = long(tg.x) * BK;
    const long key = k_start + tid / TPR;
    const bool valid = key < Nk;

    const float kscale = scale * M_LOG2E_F;
    float4 kr[DT4], vr[DT4], dk[DT4], dv[DT4];
    for (int cc = 0; cc < DT4; ++cc) {
        kr[cc] = valid ? K[(b * Nk + key) * D4 + COL(cc)] * kscale : float4(0.0f);
        vr[cc] = valid ? V[(b * Nk + key) * D4 + COL(cc)] : float4(0.0f);
        dk[cc] = float4(0.0f);
        dv[cc] = float4(0.0f);
    }

    // Causal: queries before k_start cannot see any key in this group; start at their tile.
    const long q_begin = causal ? (k_start / BQ2) * BQ2 : 0;
    for (long q0 = q_begin; q0 < Nq; q0 += BQ2) {
        for (uint idx = tid; idx < BQ2 * D4; idx += BK * TPR) {
            const bool ok = q0 + idx / D4 < Nq;
            Qs[idx]  = ok ? Q[(b * Nq + q0) * D4 + idx]  : float4(0.0f);
            dOs[idx] = ok ? dO[(b * Nq + q0) * D4 + idx] : float4(0.0f);
        }
        for (uint idx = tid; idx < BQ2; idx += BK * TPR) {
            const bool ok = q0 + idx < Nq;
            Ls[idx] = ok ? L[b * Nq + q0 + idx] * M_LOG2E_F : 0.0f;
            Ds[idx] = ok ? Dv[b * Nq + q0 + idx] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = 0; i < BQ2; ++i) {
            const long qrow = q0 + i;
            const bool vis = valid && qrow < Nq && (!causal || qrow >= key);
            float s;  ROW_DOT(kr, (&Qs[i * D4]), s);
            float dp; ROW_DOT(vr, (&dOs[i * D4]), dp);
            const float p = vis ? exp2(s - Ls[i]) : 0.0f;
            const float ds = p * (dp - Ds[i]);
            for (int cc = 0; cc < DT4; ++cc) {
                dv[cc] = fma(p,  dOs[i * D4 + COL(cc)], dv[cc]);
                dk[cc] = fma(ds, Qs[i * D4 + COL(cc)],  dk[cc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        for (int cc = 0; cc < DT4; ++cc) {
            dK[(b * Nk + key) * D4 + COL(cc)] = dk[cc] * scale;
            dV[(b * Nk + key) * D4 + COL(cc)] = dv[cc];
        }
    }
}

// ---------------------------------------------------------------------------------------
// Backward, pass 2: dQ. Threadgroup = BQ query rows x TPR threads.   dQ_i += dS_ij k_j
// ---------------------------------------------------------------------------------------
kernel void fa2_backward_dq(
    device const float4* Q      [[buffer(0)]],
    device const float4* K      [[buffer(1)]],
    device const float4* V      [[buffer(2)]],
    device const float4* dO     [[buffer(3)]],
    device const float*  L      [[buffer(4)]],
    device const float*  Dv     [[buffer(5)]],
    device float4*       dQ     [[buffer(6)]],
    constant long&       Nq     [[buffer(7)]],
    constant long&       Nk     [[buffer(8)]],
    constant float&      scale  [[buffer(9)]],
    constant long&       causal [[buffer(10)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 Ks[BK * D4];
    threadgroup float4 Vs[BK * D4];

    const uint sub = tid % TPR;
    const long b = tg.y;
    const long q_start = long(tg.x) * BQ;
    const long row = q_start + tid / TPR;
    const bool valid = row < Nq;

    const float qscale = scale * M_LOG2E_F;
    float4 q[DT4], dor[DT4], dq[DT4];
    for (int cc = 0; cc < DT4; ++cc) {
        q[cc]   = valid ? Q[(b * Nq + row) * D4 + COL(cc)] * qscale : float4(0.0f);
        dor[cc] = valid ? dO[(b * Nq + row) * D4 + COL(cc)] : float4(0.0f);
        dq[cc]  = float4(0.0f);
    }
    const float lse  = valid ? L[b * Nq + row] * M_LOG2E_F : 0.0f;
    const float drow = valid ? Dv[b * Nq + row] : 0.0f;

    const long k_end = causal ? min(Nk, q_start + BQ) : Nk;
    for (long k0 = 0; k0 < k_end; k0 += BK) {
        for (uint idx = tid; idx < BK * D4; idx += BQ * TPR) {
            const bool ok = k0 + idx / D4 < Nk;
            Ks[idx] = ok ? K[(b * Nk + k0) * D4 + idx] : float4(0.0f);
            Vs[idx] = ok ? V[(b * Nk + k0) * D4 + idx] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = 0; j < BK; ++j) {
            const long key = k0 + j;
            const bool vis = valid && key < Nk && (!causal || key <= row);
            float s;  ROW_DOT(q, (&Ks[j * D4]), s);
            float dp; ROW_DOT(dor, (&Vs[j * D4]), dp);
            const float p = vis ? exp2(s - lse) : 0.0f;
            const float ds = p * (dp - drow);
            for (int cc = 0; cc < DT4; ++cc) dq[cc] = fma(ds, Ks[j * D4 + COL(cc)], dq[cc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        for (int cc = 0; cc < DT4; ++cc) dQ[(b * Nq + row) * D4 + COL(cc)] = dq[cc] * scale;
    }
}
"""


def _config(d: int) -> dict[str, int]:
    """Compile-time sizes for head dim d.

    BQ / BK: query / key rows per tile in the forward and dQ kernels. BQ2: query rows per tile
    in the dK/dV kernel. TPR: threads per row.
    Threadgroup memory on Apple GPUs is 32 KiB. The forward and dQ kernels keep a K and a V
    tile there (2 * BK * d * 4 bytes: 16 KiB at d = 64, 32 KiB at d = 128). The dK/dV kernel
    keeps a Q tile, a dO tile and BQ2 values each of L and D, which does not fit at d = 128
    with 32 rows, so it uses 16 there.

    TPR is chosen so each thread owns about 16 floats of a row (4 float4s). A sweep at
    N = 4096 (scratch tuning on a shared GPU, not part of the saved results) gave, for the backward kernels at
    d = 64, roughly 740 ms with TPR = 1, 115 ms with 2, 45 ms with 4 and 47 ms with 8; at
    d = 128 the best was TPR = 8. Fewer floats per thread means fewer registers per thread
    and so more threads resident on the GPU at once.
    """
    tpr = 1
    while tpr * 2 * 16 <= d and (d // 4) % (tpr * 2) == 0:
        tpr *= 2
    return dict(D=d, BQ=32, BK=32, BQ2=32 if d <= 64 else 16, TPR=tpr)


@lru_cache(maxsize=None)
def _library(d: int):
    cfg = _config(d)
    defines = "".join(f"#define {k} {v}\n" for k, v in cfg.items())
    return torch.mps.compile_shader(defines + _KERNELS), cfg


def _check(q: Tensor, k: Tensor, v: Tensor):
    if q.device.type != "mps":
        raise ValueError("the Metal kernel needs MPS tensors")
    if not (q.dtype == k.dtype == v.dtype == torch.float32):
        raise ValueError("the Metal kernel supports float32 only")
    d = q.shape[-1]
    if d % 4 or d > 128:
        raise ValueError(f"head dim must be a multiple of 4 and <= 128, got {d}")
    if k.shape != v.shape or k.shape[-1] != d or k.shape[:-2] != q.shape[:-2]:
        raise ValueError("incompatible shapes")


def metal_flash_forward(q: Tensor, k: Tensor, v: Tensor, is_causal: bool) -> tuple[Tensor, Tensor]:
    """q: (B, Nq, d), k/v: (B, Nk, d), contiguous float32 on MPS. Returns O and L."""
    B, Nq, d = q.shape
    Nk = k.shape[1]
    lib, c = _library(d)
    o = torch.empty_like(q)
    lse = torch.empty(B, Nq, device=q.device, dtype=torch.float32)
    n_tiles = (Nq + c["BQ"] - 1) // c["BQ"]
    lib.fa2_forward(q, k, v, o, lse, Nq, Nk, 1.0 / math.sqrt(d), int(is_causal),
                    threads=(n_tiles * c["BQ"] * c["TPR"], B), group_size=(c["BQ"] * c["TPR"], 1))
    return o, lse


def metal_flash_backward(q, k, v, o, lse, do, is_causal) -> tuple[Tensor, Tensor, Tensor]:
    B, Nq, d = q.shape
    Nk = k.shape[1]
    lib, c = _library(d)
    scale = 1.0 / math.sqrt(d)
    # D_i = rowsum(dO_i * O_i): an O(N d) elementwise op, done in PyTorch before the kernels
    # because both of them need it.
    D = (do * o).sum(dim=-1).contiguous()
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    n_k_tiles = (Nk + c["BK"] - 1) // c["BK"]
    lib.fa2_backward_dkdv(q, k, v, do, lse, D, dk, dv, Nq, Nk, scale, int(is_causal),
                          threads=(n_k_tiles * c["BK"] * c["TPR"], B), group_size=(c["BK"] * c["TPR"], 1))
    n_q_tiles = (Nq + c["BQ"] - 1) // c["BQ"]
    lib.fa2_backward_dq(q, k, v, do, lse, D, dq, Nq, Nk, scale, int(is_causal),
                        threads=(n_q_tiles * c["BQ"] * c["TPR"], B), group_size=(c["BQ"] * c["TPR"], 1))
    return dq, dk, dv


class FlashAttention2Metal(torch.autograd.Function):
    """Same interface as systems.flash_attention.FlashAttention2, running the Metal kernels.
    Saves only Q, K, V, O and L for the backward pass."""

    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, v: Tensor, is_causal: bool = False):
        _check(q, k, v)
        lead = q.shape[:-2]
        q3, k3, v3 = (t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous() for t in (q, k, v))
        o, lse = metal_flash_forward(q3, k3, v3, is_causal)
        ctx.save_for_backward(q3, k3, v3, o, lse)
        ctx.is_causal, ctx.lead = is_causal, lead
        ctx.mark_non_differentiable(lse)
        return o.reshape(*lead, *o.shape[-2:]), lse.reshape(*lead, lse.shape[-1])

    @staticmethod
    def backward(ctx, do: Tensor, _dlse):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = metal_flash_backward(q, k, v, o, lse, do.reshape(o.shape).contiguous(), ctx.is_causal)
        lead = ctx.lead
        return (dq.reshape(*lead, *dq.shape[-2:]), dk.reshape(*lead, *dk.shape[-2:]),
                dv.reshape(*lead, *dv.shape[-2:]), None)


def flash_attention_metal(q: Tensor, k: Tensor, v: Tensor, is_causal: bool = False) -> Tensor:
    return FlashAttention2Metal.apply(q, k, v, is_causal)[0]
