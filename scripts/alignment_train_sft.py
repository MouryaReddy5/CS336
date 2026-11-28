"""Supervised fine-tuning on GSM8K reference solutions in the r1_zero format (section 4).

    python scripts/alignment_train_sft.py --n-examples 512 --epochs 4 --out runs/alignment_sft_512

Each training example is the r1_zero prompt for a GSM8K train question and,
as the response, the reference solution followed by
"</think> <answer> N </answer>". The loss is the mean negative log-likelihood
per response token over each optimizer batch. The model is evaluated with
greedy decoding on the 500 validation questions every --eval-every steps.
"""

from __future__ import annotations

import argparse
import functools
import json
import random
import time
from pathlib import Path

import torch

from alignment.data import load_gsm8k, r1_zero_prompt, r1_zero_sft_response
from alignment.evaluate import evaluate
from alignment.generation import MLXGenerator
from alignment.lora import merged_state_dict
from alignment.policy import (
    JsonlLogger,
    cosine_lr,
    get_device,
    limit_memory,
    load_policy,
    load_training_state,
    save_merged,
    save_training_state,
)
from alignment.sft import get_response_log_probs, sft_microbatch_train_step, tokenize_prompt_and_output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-examples", type=int, default=0, help="0 = all 6,973 training examples")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--microbatch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=64)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=500, help="validation questions per periodic eval")
    ap.add_argument("--eval-max-tokens", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    limit_memory()

    train = load_gsm8k("train")
    random.Random(args.seed).shuffle(train)
    if args.n_examples:
        train = train[: args.n_examples]
    val = load_gsm8k("val")[: args.eval_n]
    total_steps = max(1, round(len(train) * args.epochs / args.batch_size))
    grad_accum = args.batch_size // args.microbatch_size
    assert grad_accum * args.microbatch_size == args.batch_size

    # Gradient checkpointing: the transformer body recomputes its activations in
    # backward instead of storing them, which keeps peak memory under the cap set
    # by limit_memory() on this shared machine, at the cost of one extra forward.
    model, tok, params = load_policy(args.model, args.lora_rank, args.lora_alpha, device,
                                     gradient_checkpointing=True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    gen = MLXGenerator(args.model, tok)
    log = JsonlLogger(out / "log.jsonl")

    step = 0
    state_path = out / "state.pt"
    if state_path.exists():
        step = load_training_state(state_path, model, opt)["step"]
        print(f"resumed at step {step}")

    # The data order is a pure function of (seed, epoch), so resuming reproduces it.
    @functools.lru_cache(maxsize=2)
    def epoch_order(epoch: int) -> list[int]:
        order = list(range(len(train)))
        random.Random(args.seed * 1000 + epoch).shuffle(order)
        return order

    def batch_for_step(s: int) -> list:
        idx = range(s * args.batch_size, (s + 1) * args.batch_size)
        return [train[epoch_order(i // len(train))[i % len(train)]] for i in idx]

    def run_eval(s: int):
        model.eval()
        gen.load_state_dict(merged_state_dict(model))
        torch.mps.empty_cache() if device.type == "mps" else None
        t = time.time()
        metrics, _ = evaluate(gen, val, "r1_zero", args.eval_max_tokens)
        log.log({"step": s, "eval": True, "val_accuracy": metrics["accuracy"], "val_format_rate": metrics["format_rate"],
                 "val_mean_response_tokens": metrics["mean_response_tokens"], "eval_seconds": round(time.time() - t, 1)})
        model.train()

    if step == 0:
        run_eval(0)
    model.train()
    while step < total_steps:
        t0 = time.time()
        lr = cosine_lr(step, args.lr, max(1, int(args.warmup_frac * total_steps)), total_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = batch_for_step(step)
        prompts = [r1_zero_prompt(ex.question) for ex in batch]
        responses = [r1_zero_sft_response(ex) for ex in batch]
        # Normalise by the number of response tokens in the whole optimizer
        # batch, so the summed microbatch losses are the per-token mean NLL.
        # sft_microbatch_train_step averages per-example sums over the
        # microbatch and divides by grad_accum, hence this constant.
        n_tokens = sum(len(tok.encode(r)) for r in responses)
        norm_const = n_tokens / (args.microbatch_size * grad_accum)
        total_loss, ent_sum, ent_n = 0.0, 0.0, 0
        for i in range(0, args.batch_size, args.microbatch_size):
            enc = tokenize_prompt_and_output(prompts[i : i + args.microbatch_size],
                                             responses[i : i + args.microbatch_size], tok)
            enc = {k: v.to(device) for k, v in enc.items()}
            out_lp = get_response_log_probs(model, enc["input_ids"], enc["labels"], return_token_entropy=True)
            loss, _ = sft_microbatch_train_step(out_lp["log_probs"], enc["response_mask"], grad_accum, norm_const)
            total_loss += loss.item()
            ent_sum += (out_lp["token_entropy"] * enc["response_mask"]).sum().item()
            ent_n += enc["response_mask"].sum().item()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        log.log({"step": step, "train_loss": total_loss, "entropy": ent_sum / ent_n, "grad_norm": grad_norm,
                 "lr": lr, "step_seconds": round(time.time() - t0, 2)})
        if step % args.eval_every == 0 or step == total_steps:
            run_eval(step)
        if step % args.save_every == 0 or step == total_steps:
            save_training_state(state_path, model, opt, step)
    save_merged(model, tok, out / "final")
    print("saved", out / "final")


if __name__ == "__main__":
    main()
