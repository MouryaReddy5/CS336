"""Attention benchmarks on MPS (A2 sections 1.2 and 1.3), float32.

  naive   Naive attention (and its torch.compile version): forward time, memory held for the
          backward pass, backward time, for batch 8, one head, head dim d in {16, 32, 64, 128}
          and sequence length N in {256, ..., 16384}, non-causal (the handout's 1.2 setup).
  flash   Causal attention, batch 1, one head, N = 128 ... 65536 and d in {16, 32, 64, 128}:
          naive, naive + torch.compile, F.scaled_dot_product_attention (PyTorch's fused MPS
          kernel, used only as a baseline), our Metal FlashAttention-2 kernels, and our tiled
          PyTorch FlashAttention-2 (short sequences only; its tile loops run in Python).

Each (implementation, d) pair runs in its own subprocess and sweeps N upwards until it runs
out of memory or gets too slow, so a failure never contaminates the next measurement.
Backward time is reported as (forward+backward) - forward, both measured with
torch.mps.synchronize() around every step.

Usage: python scripts/systems_benchmark_attention.py naive|flash
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from systems.attention import naive_attention  # noqa: E402
from systems.benchmark import environment, is_oom, mps_memory, save_json, summarize, timed  # noqa: E402

HEAD_DIMS = [16, 32, 64, 128]


def make_impl(name: str):
    if name == "naive":
        return naive_attention
    if name == "naive_compiled":
        return torch.compile(naive_attention)
    if name == "sdpa":
        return lambda q, k, v, c: F.scaled_dot_product_attention(q, k, v, is_causal=c)
    if name == "metal_fa2":
        from systems.flash_metal import flash_attention_metal
        return flash_attention_metal
    if name == "torch_fa2":
        from systems.flash_attention import flash_attention_torch
        return flash_attention_torch
    raise ValueError(name)


def measure(impl, batch: int, n: int, d: int, causal: bool, max_seconds: float) -> dict:
    dev = "mps"
    torch.manual_seed(0)
    q, k, v = (torch.randn(batch, n, d, device=dev, requires_grad=True) for _ in range(3))
    do = torch.randn(batch, n, d, device=dev)

    def fwd():
        with torch.no_grad():
            impl(q, k, v, causal)

    def fwd_bwd():
        impl(q, k, v, causal).backward(do)
        q.grad = k.grad = v.grad = None

    # The first calls compile (torch.compile, Metal pipelines) and are excluded. Then one
    # timed call picks a step count that keeps each configuration to roughly max_seconds.
    import time
    t0 = time.perf_counter()
    fwd_bwd()
    torch.mps.synchronize()
    first = time.perf_counter() - t0
    calib = timed(fwd_bwd, dev, warmup=2, steps=1)[0]
    steps = int(max(5, min(100, max_seconds / max(calib, 1e-5) / 2)))

    f = summarize(timed(fwd, dev, warmup=3, steps=steps))
    torch.mps.empty_cache()
    base = torch.mps.current_allocated_memory()
    out = impl(q, k, v, causal)
    torch.mps.synchronize()
    saved = (torch.mps.current_allocated_memory() - base) / 2**20  # output + tensors kept for backward
    del out
    fb = summarize(timed(fwd_bwd, dev, warmup=3, steps=steps))
    return {"forward_ms": f["mean_ms"], "forward_std_ms": f["std_ms"],
            "fwd_bwd_ms": fb["mean_ms"], "fwd_bwd_std_ms": fb["std_ms"],
            "backward_ms": fb["mean_ms"] - f["mean_ms"], "steps": steps,
            "memory_for_backward_mib": saved, "first_call_s": first}


def run_single(impl_name: str, d: int, batch: int, seqs: list[int], causal: bool, max_seconds: float):
    impl = make_impl(impl_name)
    for n in seqs:
        row = dict(impl=impl_name, d=d, n=n, batch=batch, causal=causal)
        try:
            row.update(measure(impl, batch, n, d, causal, max_seconds))
        except Exception as e:  # OOM shows up as RuntimeError from MPS / torch.compile
            row["error"] = "out of memory" if is_oom(e) else f"{type(e).__name__}: {str(e)[:200]}"
            print("RESULT " + json.dumps(row), flush=True)
            break
        print("RESULT " + json.dumps(row), flush=True)
        torch.mps.empty_cache()
        if row["fwd_bwd_ms"] > 20_000:  # too slow to keep sweeping (the Python-loop version)
            break


def spawn(**kw) -> list[dict]:
    env = dict(os.environ)
    env.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")  # fail fast instead of swapping
    env.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "1.0")
    p = subprocess.run([sys.executable, __file__, "single", json.dumps(kw)], capture_output=True,
                       text=True, env=env)
    rows = [json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if p.returncode != 0:  # e.g. the process was killed by an allocation failure in Metal
        last = p.stderr.strip().splitlines()[-1:] or ["?"]
        done = {r["n"] for r in rows}
        nxt = next((n for n in kw["seqs"] if n not in done), None)
        if nxt is not None:
            rows.append(dict(impl=kw["impl_name"], d=kw["d"], n=nxt, batch=kw["batch"],
                             causal=kw["causal"], error=f"process died: {last[0][:200]}"))
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["naive", "flash", "single"])
    ap.add_argument("config", nargs="?")
    ap.add_argument("--max-seconds", type=float, default=3.0)
    args = ap.parse_args()
    if args.what == "single":
        run_single(**json.loads(args.config))
        return

    env = environment()
    rows = []
    if args.what == "naive":
        seqs = [256, 1024, 4096, 8192, 16384]
        for impl in ("naive", "naive_compiled"):
            for d in HEAD_DIMS:
                rows += spawn(impl_name=impl, d=d, batch=8, seqs=seqs, causal=False,
                              max_seconds=args.max_seconds)
    else:
        seqs = [2**i for i in range(7, 17)]  # 128 ... 65536
        for impl in ("naive", "naive_compiled", "sdpa", "metal_fa2", "torch_fa2"):
            for d in HEAD_DIMS:
                s = seqs if impl != "torch_fa2" else [n for n in seqs if n <= 4096]
                rows += spawn(impl_name=impl, d=d, batch=1, seqs=s, causal=True,
                              max_seconds=args.max_seconds)
    env["other_jobs_at_end"] = environment()["other_jobs_at_start"]
    print("wrote", save_json(f"attention_{args.what}.json", {"environment": env, "results": rows}))


if __name__ == "__main__":
    main()
