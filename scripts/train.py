"""Train a Transformer LM on pre-tokenized data.

    python scripts/train.py --train runs/train.npy --val runs/valid.npy --out runs/base
"""
import argparse
import json
import math
import os
import time

import numpy as np
import contextlib

import torch

from minilm.model import TransformerLM
from minilm.training import AdamW, clip_grad_norm, cross_entropy, get_batch, lr_cosine_schedule, save_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--val", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--vocab-size", type=int, default=10000)
ap.add_argument("--context-length", type=int, default=256)
ap.add_argument("--d-model", type=int, default=512)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--d-ff", type=int, default=1344)
ap.add_argument("--rope-theta", type=float, default=10000.0)
ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--steps", type=int, default=5000)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--min-lr", type=float, default=3e-4)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--weight-decay", type=float, default=0.1)
ap.add_argument("--beta2", type=float, default=0.95)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--eval-batches", type=int, default=20)
ap.add_argument("--max-minutes", type=float, default=None, help="stop early after this much wall time")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none", help="autocast matmuls to lower precision")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
a = ap.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
train = np.load(a.train, mmap_mode="r")
val = np.load(a.val, mmap_mode="r")

model = TransformerLM(a.vocab_size, a.context_length, a.d_model, a.layers, a.heads, a.d_ff, a.rope_theta, device=a.device)
opt = AdamW(model.parameters(), lr=a.lr, betas=(0.9, a.beta2), weight_decay=a.weight_decay)
print(f"device {a.device} · {model.num_params() / 1e6:.2f}M non-embedding params · "
      f"{model.num_params(False) / 1e6:.2f}M total · {len(train) / 1e6:.0f}M train tokens")

# a fixed set of validation batches so every evaluation is comparable
rng_state = np.random.get_state()
np.random.seed(1234)
val_batches = [get_batch(val, a.batch_size, a.context_length, a.device) for _ in range(a.eval_batches)]
np.random.set_state(rng_state)


@torch.no_grad()
def evaluate():
    model.eval()
    with autocast():
        loss = sum(cross_entropy(model(x).flatten(0, 1), y.flatten()).item() for x, y in val_batches) / len(val_batches)
    model.train()
    return loss


amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.amp)
autocast = (lambda: torch.autocast(device_type=a.device, dtype=amp_dtype)) if amp_dtype else contextlib.nullcontext

log = open(f"{a.out}/log.jsonl", "w")
json.dump(vars(a), open(f"{a.out}/config.json", "w"), indent=2)
t0 = time.time()
tokens_per_step = a.batch_size * a.context_length
step = 0
for step in range(1, a.steps + 1):
    lr = lr_cosine_schedule(step, a.lr, a.min_lr, a.warmup, a.steps)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = get_batch(train, a.batch_size, a.context_length, a.device)
    with autocast():
        logits = model(x)
    loss = cross_entropy(logits.flatten(0, 1), y.flatten())  # loss always in float32
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = clip_grad_norm(model.parameters(), a.clip)
    opt.step()
    if step % 50 == 0 or step == 1:
        rec = {"step": step, "tokens": step * tokens_per_step, "train_loss": loss.item(), "lr": lr,
               "grad_norm": gnorm, "elapsed_s": time.time() - t0}
        if step % a.eval_every == 0 or step == a.steps:
            rec["val_loss"] = evaluate()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        tps = step * tokens_per_step / (time.time() - t0)
        print(f"step {step:5d} · loss {rec['train_loss']:.3f}" + (f" · val {rec['val_loss']:.3f}" if "val_loss" in rec else "")
              + f" · lr {lr:.2e} · {tps / 1e3:.1f}k tok/s", flush=True)
    if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
        break

final = evaluate()
log.write(json.dumps({"step": step, "tokens": step * tokens_per_step, "val_loss": final, "elapsed_s": time.time() - t0, "final": True}) + "\n")
log.close()
save_checkpoint(model, opt, step, f"{a.out}/model.pt")
print(f"done: {step} steps, {step * tokens_per_step / 1e6:.1f}M tokens, final val loss {final:.4f} "
      f"(perplexity {math.exp(final):.2f}), {(time.time() - t0) / 60:.1f} min")
