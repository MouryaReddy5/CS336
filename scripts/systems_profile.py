"""Where the forward pass spends its time on MPS (A2 section 1.1.4, adapted).

The handout uses NVIDIA Nsight Systems to see per-kernel GPU time. On a Mac neither Nsight
nor a GPU timeline in torch.profiler exists (torch.profiler has no MPS activity; its CPU
activity only sees the time spent *queuing* Metal work). This script shows that, then does
the breakdown by hand: each piece of one Transformer block (and the output layer and loss)
is run on its own, many times, with torch.mps.synchronize() around the measurement. Matmul
FLOPs are counted analytically so achieved throughput can be compared with the
memory-bound pieces (softmax, norms, elementwise ops).

Defaults: the handout's "small" model (d_model 768, 12 heads, d_ff 3072), batch 4, context 512.

Usage: python scripts/systems_profile.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from minilm.model import RMSNorm, RotaryEmbedding, SwiGLU, TransformerLM, softmax  # noqa: E402
from minilm.model import Linear  # noqa: E402
from minilm.training import cross_entropy  # noqa: E402
from systems.benchmark import MODEL_SIZES, VOCAB_SIZE, environment, save_json, summarize, timed  # noqa: E402

DEV = "mps"


def profiler_vs_wall(cfg, batch, ctx):
    model = TransformerLM(VOCAB_SIZE, ctx, **cfg, device=DEV)
    x = torch.randint(0, VOCAB_SIZE, (batch, ctx), device=DEV)
    for _ in range(3):
        model(x).sum().backward()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        model(x).sum().backward()
        torch.mps.synchronize()
    wall = time.perf_counter() - t0
    ka = prof.key_averages()
    self_cpu = sum(e.self_cpu_time_total for e in ka) / 1e3  # microseconds -> ms
    top = sorted(ka, key=lambda e: -e.self_cpu_time_total)[:8]
    return {"wall_ms": 1e3 * wall, "profiler_self_cpu_ms": self_cpu,
            "top_ops_self_cpu_ms": {e.key: e.self_cpu_time_total / 1e3 for e in top}}


def breakdown(cfg, batch, ctx, steps=30):
    d, h, dff = cfg["d_model"], cfg["num_heads"], cfg["d_ff"]
    dk = d // h
    torch.manual_seed(0)
    x = torch.randn(batch, ctx, d, device=DEV)
    norm = RMSNorm(d, device=DEV)
    qkv = Linear(d, 3 * d, device=DEV)  # the three projections, as one matmul of the same FLOPs
    out_proj = Linear(d, d, device=DEV)
    rope = RotaryEmbedding(10000.0, dk, ctx, device=DEV)
    ffn = SwiGLU(d, dff, device=DEV)
    head = Linear(d, VOCAB_SIZE, device=DEV)
    q = torch.randn(batch, h, ctx, dk, device=DEV)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    scores = q @ k.transpose(-1, -2)
    probs = softmax(scores, -1)
    mask = torch.ones(ctx, ctx, dtype=torch.bool, device=DEV).tril()
    pos = torch.arange(ctx, device=DEV)
    logits = torch.randn(batch, ctx, VOCAB_SIZE, device=DEV)
    y = torch.randint(0, VOCAB_SIZE, (batch, ctx), device=DEV)

    T = batch * ctx
    pieces = {
        # name: (fn, matmul FLOPs)
        "RMSNorm": (lambda: norm(x), 0),
        "QKV projections": (lambda: qkv(x), 2 * T * d * 3 * d),
        "RoPE (q and k)": (lambda: (rope(q, pos), rope(k, pos)), 0),
        "attention scores QK^T": (lambda: q @ k.transpose(-1, -2), 2 * batch * h * ctx * ctx * dk),
        "causal mask + softmax": (lambda: softmax(scores.masked_fill(~mask, float("-inf")), -1), 0),
        "probabilities x V": (lambda: probs @ v, 2 * batch * h * ctx * ctx * dk),
        "output projection": (lambda: out_proj(x), 2 * T * d * d),
        "SwiGLU FFN": (lambda: ffn(x), 2 * T * d * dff * 3),
        "LM head (once per model)": (lambda: head(x), 2 * T * d * VOCAB_SIZE),
        "cross-entropy (once per model)": (lambda: cross_entropy(logits, y), 0),
    }
    rows = []
    with torch.no_grad():
        for name, (fn, flops) in pieces.items():
            s = summarize(timed(fn, DEV, warmup=5, steps=steps))
            rows.append({"piece": name, "ms": s["mean_ms"], "std_ms": s["std_ms"], "gflop": flops / 1e9,
                         "tflops_per_s": flops / (s["mean_ms"] / 1e3) / 1e12 if flops else None})
    return rows


def main():
    cfg = MODEL_SIZES["small"]
    batch, ctx = 4, 512
    prof = profiler_vs_wall(cfg, batch, ctx)
    print(f"forward+backward wall time {prof['wall_ms']:.1f} ms; torch.profiler self-CPU total "
          f"{prof['profiler_self_cpu_ms']:.1f} ms (the profiler only sees CPU-side dispatch)")
    rows = breakdown(cfg, batch, ctx)
    per_block = sum(r["ms"] for r in rows if "once per model" not in r["piece"])
    for r in rows:
        tp = f"{r['tflops_per_s']:.2f} TFLOP/s" if r["tflops_per_s"] else ""
        print(f"{r['piece']:32s} {r['ms']:8.3f} ms  {r['gflop']:8.2f} GFLOP  {tp}")
    print(f"sum of per-block pieces: {per_block:.2f} ms")
    print("wrote", save_json("profile_forward.json", {"environment": environment(), "profiler": prof,
                                                       "config": dict(cfg, batch=batch, context=ctx),
                                                       "breakdown": rows}))


if __name__ == "__main__":
    main()
