"""End-to-end benchmark of the A1 TransformerLM on MPS (A2 section 1.1).

For each configuration a fresh subprocess builds the model with random weights and random
token ids and times, per step, the forward pass (with autograd recording, as in training),
the backward pass and the AdamW step, each followed by torch.mps.synchronize(). Running every
configuration in its own process means an out-of-memory failure doesn't affect the next one
and every memory reading starts from an empty allocator.

If a full training step does not fit, the script falls back to forward+backward without an
optimizer, then to an inference-only forward pass (torch.no_grad), and records what fit.

Usage:
  python scripts/systems_benchmark_model.py timing      # sizes x {fp32, bf16}, context 512
  python scripts/systems_benchmark_model.py warmup      # per-step times with no warm-up
  python scripts/systems_benchmark_model.py memory      # one size, several context lengths
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from minilm.model import TransformerLM  # noqa: E402
from minilm.training import AdamW, cross_entropy  # noqa: E402
from systems.benchmark import (MODEL_SIZES, VOCAB_SIZE, environment, is_oom, mps_memory,  # noqa: E402
                               save_json, summarize, synchronize)

MODES = ["train", "forward_backward", "inference"]


def run_single(size: str, context: int, batch: int, dtype: str, mode: str, warmup: int, steps: int) -> dict:
    import time

    dev = "mps"
    torch.manual_seed(0)
    torch.mps.empty_cache()
    model = TransformerLM(VOCAB_SIZE, context, **MODEL_SIZES[size], device=dev)
    n_params = model.num_params(non_embedding=False)
    x = torch.randint(0, VOCAB_SIZE, (batch, context), device=dev)
    y = torch.randint(0, VOCAB_SIZE, (batch, context), device=dev)
    opt = AdamW(model.parameters(), lr=1e-4) if mode == "train" else None
    # Mixed precision: autocast runs matmuls in bf16 while weights, optimizer state and the
    # numerically sensitive ops (our RMSNorm and cross-entropy upcast explicitly) stay fp32.
    amp = (lambda: torch.autocast("mps", dtype=torch.bfloat16)) if dtype == "bf16" else contextlib.nullcontext
    mem = {"after_init": mps_memory()}

    rows = []
    for step in range(warmup + steps):
        t0 = time.perf_counter()
        if mode == "inference":
            with torch.no_grad(), amp():
                model(x)
            synchronize(dev)
            rows.append({"forward": time.perf_counter() - t0})
            if step == 0:
                mem["after_forward"] = mps_memory()
            continue
        with amp():
            loss = cross_entropy(model(x), y)
        synchronize(dev)
        t1 = time.perf_counter()
        if step == 0:
            mem["after_forward"] = mps_memory()  # weights + activations saved for backward
        loss.backward()
        synchronize(dev)
        t2 = time.perf_counter()
        if step == 0:
            mem["after_backward"] = mps_memory()
        if opt is not None:
            opt.step()
        model.zero_grad(set_to_none=True)
        synchronize(dev)
        t3 = time.perf_counter()
        rows.append({"forward": t1 - t0, "backward": t2 - t1, "optimizer": t3 - t2, "total": t3 - t0})
    mem["end"] = mps_memory()

    timed = rows[warmup:]
    summary = {k: summarize([r[k] for r in timed]) for k in timed[0]}
    return dict(size=size, context=context, batch=batch, dtype=dtype, mode=mode, warmup=warmup,
                steps=steps, params=n_params, summary=summary, memory=mem,
                per_step_ms=[{k: 1e3 * v for k, v in r.items()} for r in rows])


def spawn(**kw) -> dict:
    """Run one configuration in a fresh Python process; return its result or the error."""
    env = dict(os.environ)
    # Default MPS behaviour lets the pool grow to 1.7x the recommended working set and then
    # swap, which on a 24 GB machine stalls everything. With 1.0 an oversized model fails
    # fast with an out-of-memory error instead.
    env.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
    env.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "1.0")  # must not exceed the high ratio
    cmd = [sys.executable, __file__, "single", json.dumps(kw)]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    err = (p.stderr or p.stdout).strip().splitlines()
    msg = next((l for l in reversed(err) if "Error" in l or "error" in l), err[-1] if err else "?")
    return dict(kw, error=msg[:300], oom="out of memory" in msg.lower() or "watermark" in msg.lower())


def run_with_fallback(**kw) -> list[dict]:
    """Try train -> forward_backward -> inference until one fits."""
    out = []
    for mode in MODES:
        r = spawn(**kw, mode=mode)
        out.append(r)
        print(json.dumps({k: r.get(k) for k in ("size", "dtype", "context", "mode", "error")}),
              (r["summary"] if "summary" in r else ""), flush=True)
        if "error" not in r:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["timing", "warmup", "memory", "single"])
    ap.add_argument("config", nargs="?")
    ap.add_argument("--sizes", default="small,medium,large,xl,2.7B")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    if args.what == "single":
        kw = json.loads(args.config)
        try:
            print("RESULT " + json.dumps(run_single(**kw)), flush=True)
        except RuntimeError as e:
            if is_oom(e):
                print(f"RuntimeError: out of memory: {str(e)[:200]}", file=sys.stderr)
                sys.exit(1)
            raise
        return

    env = environment()
    results = []
    if args.what == "timing":
        for size in args.sizes.split(","):
            for dtype in ("fp32", "bf16"):
                results += run_with_fallback(size=size, context=512, batch=4, dtype=dtype,
                                             warmup=args.warmup, steps=args.steps)
    elif args.what == "warmup":
        # No warm-up at all: the per-step times show what the first steps cost.
        for dtype in ("fp32", "bf16"):
            results.append(spawn(size="small", context=512, batch=4, dtype=dtype, mode="train",
                                 warmup=0, steps=15))
    elif args.what == "memory":
        for size in args.sizes.split(","):
            for context in (128, 256, 512, 1024):
                for mode in ("inference", "train"):
                    for dtype in ("fp32", "bf16"):
                        r = spawn(size=size, context=context, batch=4, dtype=dtype, mode=mode,
                                  warmup=1, steps=2)
                        print(size, context, mode, dtype, r.get("memory", r.get("error")), flush=True)
                        results.append(r)
    env["other_jobs_at_end"] = environment()["other_jobs_at_start"]
    path = save_json(f"model_{args.what}.json", {"environment": env, "results": results})
    print("wrote", path)


if __name__ == "__main__":
    main()
