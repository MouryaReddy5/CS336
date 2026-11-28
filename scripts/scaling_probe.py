"""Measure training throughput (tokens/s) for each shape in the ladder with short probes,
so the sweep's compute budgets can be chosen to fit the wall-clock budget.

    python scripts/scaling_probe.py --out scaling/results/probe.json
"""
import argparse
import contextlib
import json
import time

import numpy as np
import torch

from minilm.model import TransformerLM
from minilm.training import AdamW, clip_grad_norm, cross_entropy
from scaling.shapes import CONTEXT, LADDER, VOCAB, shape_by_name, shape_name
from scaling.train_run import default_device, sample_batch, sync

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="scaling/results/probe.json")
ap.add_argument("--shapes", nargs="*", default=[shape_name(s) for s in LADDER])
ap.add_argument("--batch-sizes", nargs="*", type=int, default=[32])
ap.add_argument("--amp", nargs="*", default=["bf16"])
ap.add_argument("--steps", type=int, default=40)
a = ap.parse_args()

device = default_device()
train = np.load("runs/train.npy", mmap_mode="r")
rng = np.random.default_rng(0)
rows = []
for name in a.shapes:
    s = shape_by_name(name)
    for bs in a.batch_sizes:
        for amp in a.amp:
            model = TransformerLM(VOCAB, CONTEXT, s.d_model, s.layers, s.heads, s.d_ff, device=device)
            opt = AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
            ac = (lambda: torch.autocast(device_type=device, dtype=torch.bfloat16)) if amp == "bf16" else contextlib.nullcontext

            def step():
                x, y = sample_batch(rng, train, bs, CONTEXT, device)
                with ac():
                    logits = model(x)
                loss = cross_entropy(logits.flatten(0, 1), y.flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                clip_grad_norm(model.parameters(), 1.0)
                opt.step()

            for _ in range(5):  # warm-up: kernel compilation, allocator
                step()
            sync(device)
            t = time.time()
            for _ in range(a.steps):
                step()
            sync(device)
            dt = (time.time() - t) / a.steps
            tps = bs * CONTEXT / dt
            row = {"shape": name, "n": s.n, "batch_size": bs, "amp": amp, "sec_per_step": dt, "tokens_per_second": tps,
                   "flops_per_second_6n": 6 * s.n * tps,
                   "mps_driver_gb": torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else None}
            rows.append(row)
            print(json.dumps(row), flush=True)
            del model, opt
            if device == "mps":
                torch.mps.empty_cache()
json.dump({"device": device, "rows": rows, "time": time.strftime("%Y-%m-%d %H:%M")}, open(a.out, "w"), indent=2)
