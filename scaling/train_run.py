"""Train one model of a given shape on a given number of tokens, resumably.

    python -m scaling.train_run --shape 256x4 --tokens 6.5e6 --out runs/scaling/iso/1e14_256x4

This is the A1 training loop (same model, AdamW, cosine schedule, clipping, bf16 autocast)
with three additions the scaling study needs:

* the run length is given in tokens (D), and the schedule is derived from it, so every
  run decays its learning rate to the floor exactly at its last step. A run that is cut
  short of its schedule would understate how good that (N, D) pair can be, which is the
  mistake Chinchilla pointed out in Kaplan et al.'s fixed-schedule analysis;
* it checkpoints every few minutes (model, optimizer, step and the data-sampler RNG) and
  picks up from the checkpoint if restarted, so an interrupted sweep loses little;
* the final loss is measured on a fixed, contiguous slice of the validation set that is
  the same for every run, so differences between runs are not sampling noise in the
  evaluation itself.

When a run finishes it writes ``result.json``; a run directory that has one is skipped.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time

import numpy as np
import torch

from minilm.model import TransformerLM
from minilm.training import AdamW, clip_grad_norm, cross_entropy, lr_cosine_schedule
from scaling.shapes import CONTEXT, VOCAB, shape_by_name


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def val_windows(val: np.ndarray, n_tokens: int, context: int) -> tuple[np.ndarray, np.ndarray]:
    """Non-overlapping windows from the start of the validation set: deterministic, and
    every token is scored exactly once."""
    n_win = n_tokens // context
    need = n_win * context + 1
    assert len(val) >= need, f"validation set too small: {len(val)} < {need}"
    flat = np.asarray(val[:need], dtype=np.int64)
    x = flat[:-1].reshape(n_win, context)
    y = flat[1:].reshape(n_win, context)
    return x, y


@torch.no_grad()
def evaluate(model, x: np.ndarray, y: np.ndarray, batch: int, device: str, autocast) -> float:
    """Token-weighted mean cross-entropy over all windows (all windows have equal length,
    so the mean of per-batch means would differ only for a ragged last batch)."""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i : i + batch]).to(device)
        yb = torch.from_numpy(y[i : i + batch]).to(device)
        with autocast():
            logits = model(xb)
        total += cross_entropy(logits.flatten(0, 1), yb.flatten()).item() * yb.numel()
        count += yb.numel()
    model.train()
    return total / count


def sample_batch(rng: np.random.Generator, data: np.ndarray, batch: int, context: int, device: str):
    starts = rng.integers(0, len(data) - context, size=batch)
    xy = np.stack([data[s : s + context + 1] for s in starts]).astype(np.int64)
    xy = torch.from_numpy(xy).to(device)
    return xy[:, :-1], xy[:, 1:]


def run(cfg: dict) -> dict:
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/result.json"):
        print(f"{out}: already done")
        return json.load(open(f"{out}/result.json"))
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)

    device = cfg["device"]
    shape = shape_by_name(cfg["shape"])
    tokens_per_step = cfg["batch_size"] * CONTEXT
    steps = max(1, round(cfg["tokens"] / tokens_per_step))
    warmup = max(10, round(cfg["warmup_frac"] * steps))
    warmup = min(warmup, max(1, steps // 2))
    peak_lr, min_lr = cfg["lr"], cfg["lr"] * cfg["min_lr_frac"]

    torch.manual_seed(cfg["seed"])
    model = TransformerLM(VOCAB, CONTEXT, shape.d_model, shape.layers, shape.heads, shape.d_ff, device=device)
    assert model.num_params() == shape.n
    opt = AdamW(model.parameters(), lr=peak_lr, betas=(0.9, cfg["beta2"]), weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(cfg["seed"])

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg["amp"])
    autocast = (lambda: torch.autocast(device_type=device, dtype=amp_dtype)) if amp_dtype else contextlib.nullcontext

    train = np.load(cfg["train"], mmap_mode="r")
    val = np.load(cfg["val"], mmap_mode="r")
    vx, vy = val_windows(val, cfg["eval_tokens"], CONTEXT)
    # a quarter of the validation windows for the cheap mid-run evaluations
    vx_small, vy_small = vx[: len(vx) // 4], vy[: len(vy) // 4]
    mid_evals = {round(steps * f) for f in (0.25, 0.5, 0.75)} - {0, steps}

    start_step, train_seconds = 0, 0.0
    ckpt_path = f"{out}/ckpt.pt"
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        start_step, train_seconds = ck["step"], ck["train_seconds"]
        # drop log lines written after the checkpoint so the log has no duplicate steps
        if os.path.exists(f"{out}/log.jsonl"):
            keep = [l for l in open(f"{out}/log.jsonl") if json.loads(l)["step"] <= start_step]
            open(f"{out}/log.jsonl", "w").writelines(keep)
        print(f"{out}: resuming at step {start_step}/{steps}")
    # append after a resume; otherwise start a fresh log (a run killed before its first
    # checkpoint restarts from step 0, and its old lines must not be kept)
    log = open(f"{out}/log.jsonl", "a" if start_step else "w")

    log_every = max(1, steps // 100)
    n = shape.n
    print(f"{out}: {cfg['shape']} N={n / 1e6:.2f}M D={steps * tokens_per_step / 1e6:.2f}M "
          f"steps={steps} warmup={warmup} lr={peak_lr:g} device={device}", flush=True)

    peak_mem = 0
    t_last_ckpt = time.time()
    sync(device)
    t0 = time.time()
    for step in range(start_step + 1, steps + 1):
        lr = lr_cosine_schedule(step, peak_lr, min_lr, warmup, steps)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = sample_batch(rng, train, cfg["batch_size"], CONTEXT, device)
        opt.zero_grad(set_to_none=True)
        # Gradient accumulation over micro-batches only lowers peak memory (attention
        # scores and logits scale with the micro-batch); each micro-loss is divided by
        # the number of chunks, so the gradient equals that of the full batch.
        k = cfg["grad_accum"]
        loss = 0.0
        for xm, ym in zip(x.chunk(k), y.chunk(k)):
            with autocast():
                logits = model(xm)
            lm = cross_entropy(logits.flatten(0, 1), ym.flatten()) / k
            lm.backward()
            loss = loss + lm.detach()
        gnorm = clip_grad_norm(model.parameters(), cfg["clip"])
        opt.step()

        if step % log_every == 0 or step == 1 or step in mid_evals:
            loss_v = loss.item()  # forces a sync, so the clock below is honest
            if not math.isfinite(loss_v):
                raise RuntimeError(f"non-finite loss at step {step}")
            rec = {"step": step, "tokens": step * tokens_per_step, "train_loss": loss_v, "lr": lr,
                   "grad_norm": gnorm, "train_seconds": train_seconds + time.time() - t0}
            if step in mid_evals:
                te = time.time()
                rec["val_loss_small"] = evaluate(model, vx_small, vy_small, 64, device, autocast)
                t0 += time.time() - te  # evaluation time is not training time
            if device == "mps":
                peak_mem = max(peak_mem, torch.mps.driver_allocated_memory())
            log.write(json.dumps(rec) + "\n")
            log.flush()

        if time.time() - t_last_ckpt > cfg["ckpt_minutes"] * 60 and step < steps:
            sync(device)
            tmp = ckpt_path + ".tmp"
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "train_seconds": train_seconds + time.time() - t0}, tmp)
            os.replace(tmp, ckpt_path)  # atomic: a crash mid-save never leaves a broken checkpoint
            t_last_ckpt = time.time()

    sync(device)
    train_seconds += time.time() - t0
    te = time.time()
    val_loss = evaluate(model, vx, vy, 64, device, autocast)
    eval_seconds = time.time() - te
    log.write(json.dumps({"step": steps, "tokens": steps * tokens_per_step, "val_loss": val_loss,
                          "train_seconds": train_seconds, "final": True}) + "\n")
    log.close()

    d = steps * tokens_per_step
    result = {
        **cfg, **shape.as_dict(),
        "steps": steps, "warmup": warmup, "D": d,
        "flops_6nd": 6 * n * d,
        "flops_6nd_body": 6 * shape.n_body * d,
        "flops_attn": shape.attn_flops_per_token() * d,
        "val_loss": val_loss,
        "train_seconds": train_seconds, "eval_seconds": eval_seconds,
        "tokens_per_second": d / train_seconds,  # train_seconds accumulates across resumes
        "peak_mps_driver_gb": peak_mem / 1e9,
        "resumed_from_step": start_step,
    }
    torch.save(model.state_dict(), f"{out}/model.pt")
    json.dump(result, open(f"{out}/result.json", "w"), indent=2)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"{out}: done val_loss={val_loss:.4f} in {train_seconds / 60:.1f} min "
          f"({result['tokens_per_second'] / 1e3:.1f}k tok/s)", flush=True)
    return result


def parse_args(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True, help="d_model x layers, e.g. 256x4")
    ap.add_argument("--tokens", type=float, required=True, help="training tokens D")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="runs/train.npy")
    ap.add_argument("--val", default="runs/valid.npy")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1, help="split each batch into this many micro-batches")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-tokens", type=int, default=2**19)
    ap.add_argument("--amp", choices=["none", "bf16"], default="bf16")
    ap.add_argument("--ckpt-minutes", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=default_device())
    a = ap.parse_args(argv)
    return {k: v for k, v in vars(a).items()}


if __name__ == "__main__":
    run(parse_args())
