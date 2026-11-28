"""GRPO on GSM8K train questions with the r1_zero reward (sections 6-7).

    python scripts/alignment_train_grpo.py --out runs/alignment_grpo

One GRPO step:
  1. copy the current policy into the MLX sampler;
  2. sample ``group_size`` responses (temperature 1) for each of ``n_prompts``
     training questions;
  3. score them with r1_zero_reward_fn and compute group-normalised advantages;
  4. if any update in this step is off-policy, compute the log-probs of the
     sampled responses under the policy that generated them ("old" policy);
  5. take ``epochs_per_rollout_batch * rollout_batch / train_batch_size``
     optimizer steps on the policy-gradient loss.

Rerunning the same command resumes from the last saved state.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from alignment.data import R1_ZERO_STOP, load_gsm8k, r1_zero_prompt
from alignment.evaluate import evaluate
from alignment.generation import MLXGenerator
from alignment.grader import r1_zero_reward_fn
from alignment.grpo import compute_group_normalized_rewards, grpo_microbatch_train_step, token_budget_microbatches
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
from alignment.sft import get_response_log_probs, tokenize_prompt_and_output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="initial policy (hub id or saved dir)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-steps", type=int, default=150)
    ap.add_argument("--n-prompts", type=int, default=16, help="questions per rollout batch")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--train-batch-size", type=int, default=64, help="rollouts per optimizer step")
    ap.add_argument("--epochs-per-rollout-batch", type=int, default=1)
    ap.add_argument("--loss-type", default="grpo_clip", choices=["no_baseline", "reinforce_with_baseline", "grpo_clip"])
    ap.add_argument("--cliprange", type=float, default=0.2)
    ap.add_argument("--no-std-normalization", action="store_true")
    ap.add_argument("--advantage-eps", type=float, default=1e-6)
    ap.add_argument("--length-normalization", default="masked_mean", choices=["masked_mean", "masked_normalize"])
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=5)
    ap.add_argument("--min-lr-ratio", type=float, default=1.0, help="1.0 = constant LR after warmup")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=64)
    ap.add_argument("--microbatch-tokens", type=int, default=640, help="padded tokens per forward pass")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--eval-max-tokens", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    limit_memory()

    rollout_batch = args.n_prompts * args.group_size
    assert rollout_batch % args.train_batch_size == 0
    updates_per_rollout = args.epochs_per_rollout_batch * rollout_batch // args.train_batch_size
    # Only the very first update after sampling is exactly on-policy. If there
    # is more than one, the later ones need log-probs from the sampling policy.
    off_policy = updates_per_rollout > 1
    assert args.loss_type == "grpo_clip" or not off_policy, "off-policy updates need the clipped importance ratio"

    train = load_gsm8k("train")
    val = load_gsm8k("val")[: args.eval_n]
    # Gradient checkpointing: the transformer body recomputes its activations in
    # backward instead of storing them, which keeps peak memory under the cap set
    # by limit_memory() on this shared machine, at the cost of one extra forward.
    model, tok, params = load_policy(args.model, args.lora_rank, args.lora_alpha, device,
                                     gradient_checkpointing=True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    gen = MLXGenerator(args.model, tok)
    log = JsonlLogger(out / "log.jsonl")
    samples_path = out / "rollouts.jsonl"

    step = 0
    state_path = out / "state.pt"
    if state_path.exists():
        step = load_training_state(state_path, model, opt)["step"]
        print(f"resumed at step {step}")

    def run_eval(s: int):
        model.eval()
        gen.load_state_dict(merged_state_dict(model))
        t = time.time()
        m, _ = evaluate(gen, val, "r1_zero", args.eval_max_tokens)
        log.log({"step": s, "eval": True, "val_accuracy": m["accuracy"], "val_format_rate": m["format_rate"],
                 "val_mean_response_tokens": m["mean_response_tokens"], "eval_seconds": round(time.time() - t, 1)})

    if step == 0:
        run_eval(0)

    while step < args.n_steps:
        t0 = time.time()
        lr = cosine_lr(step, args.lr, args.warmup_steps, args.n_steps, args.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr

        # 1-2. Sync and sample. Questions and sampling noise depend only on
        # (seed, step), so a resumed run sees the same questions.
        model.eval()
        gen.load_state_dict(merged_state_dict(model))
        rng = random.Random(args.seed * 1_000_003 + step)
        questions = rng.sample(train, args.n_prompts)
        prompts = [r1_zero_prompt(q.question) for q in questions for _ in range(args.group_size)]
        gts = [q.answer for q in questions for _ in range(args.group_size)]
        t_gen = time.time()
        rollouts = gen.generate(prompts, max_tokens=args.max_new_tokens, temperature=args.temperature,
                                stop=R1_ZERO_STOP, seed=args.seed * 1_000_003 + step, batch_size=rollout_batch)
        t_gen = time.time() - t_gen
        responses = [r.text for r in rollouts]

        # 3. Rewards and advantages.
        advantages, raw_rewards, rmeta = compute_group_normalized_rewards(
            r1_zero_reward_fn, responses, gts, args.group_size, args.advantage_eps,
            normalize_by_std=not args.no_std_normalization,
        )
        # A response that ended with EOS chose to stop: that EOS token is part
        # of the sampled action and gets the same advantage as the rest. (The
        # text from the sampler omits it, so it is added back here.)
        train_responses = [r.text + (tok.eos_token if r.finish_reason == "eos" else "") for r in rollouts]
        enc = tokenize_prompt_and_output(prompts, train_responses, tok)
        resp_lens = enc["response_mask"].sum(-1).tolist()
        prompt_lens = [len(tok.encode(p)) for p in prompts]
        seq_lens = [p + r for p, r in zip(prompt_lens, resp_lens)]
        T_full = enc["input_ids"].shape[1]

        def mb_tensors(idx: list[int]):
            """Inputs for a microbatch, trimmed to its own longest sequence."""
            t = max(seq_lens[i] for i in idx) - 1
            t = min(t, T_full)
            sel = torch.tensor(idx)
            return (enc["input_ids"][sel, :t].to(device), enc["labels"][sel, :t].to(device),
                    enc["response_mask"][sel, :t].to(device), t)

        # 4. Old-policy log-probs (only needed for off-policy updates).
        # Stored padded to the full length, since a row may later share a
        # microbatch with longer rows than it did here.
        old_log_probs = torch.zeros(rollout_batch, T_full)
        if off_policy:
            with torch.no_grad():
                for idx in token_budget_microbatches(list(range(rollout_batch)), seq_lens, 2 * args.microbatch_tokens):
                    ids, labels, _, t = mb_tensors(idx)
                    old_log_probs[torch.tensor(idx), :t] = get_response_log_probs(model, ids, labels)["log_probs"].float().cpu()

        # 5. Policy updates.
        model.train()
        t_train = time.time()
        stats = {"loss": 0.0, "entropy_sum": 0.0, "clip_sum": 0.0, "tokens": 0, "grad_norms": []}
        order = list(range(rollout_batch))
        for epoch in range(args.epochs_per_rollout_batch):
            random.Random(args.seed + step * 7919 + epoch).shuffle(order)
            for b in range(0, rollout_batch, args.train_batch_size):
                batch_idx = order[b : b + args.train_batch_size]
                for idx in token_budget_microbatches(batch_idx, seq_lens, args.microbatch_tokens):
                    ids, labels, mask, t = mb_tensors(idx)
                    out_lp = get_response_log_probs(model, ids, labels, return_token_entropy=True)
                    lp = out_lp["log_probs"]
                    old = (old_log_probs[torch.tensor(idx), :t].to(device) if off_policy
                           else lp.detach())  # on-policy: ratio is exactly 1
                    adv = advantages[idx].unsqueeze(-1).to(device)
                    raw = raw_rewards[idx].unsqueeze(-1).to(device)
                    # grpo_microbatch_train_step returns mean(per-example loss) / G.
                    # With G = train_batch_size / len(idx), the microbatch losses sum
                    # to the mean over the whole train batch, whatever the split.
                    loss, meta = grpo_microbatch_train_step(
                        lp, mask, args.train_batch_size / len(idx), args.loss_type,
                        raw_rewards=raw, advantages=adv, old_log_probs=old, cliprange=args.cliprange,
                        length_normalization=args.length_normalization,
                        normalize_constant=float(args.max_new_tokens),
                    )
                    n_tok = mask.sum().item()
                    stats["loss"] += loss.item() / updates_per_rollout
                    stats["entropy_sum"] += (out_lp["token_entropy"] * mask).sum().item()
                    stats["tokens"] += n_tok
                    if "clip_fraction" in meta:
                        stats["clip_sum"] += meta["clip_fraction"].item() * n_tok
                grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
                stats["grad_norms"].append(grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
        t_train = time.time() - t_train
        step += 1

        correct = [r == 1.0 for r in raw_rewards.tolist()]
        len_correct = [l for l, c in zip(resp_lens, correct) if c]
        len_wrong = [l for l, c in zip(resp_lens, correct) if not c]
        log.log({
            "step": step, "lr": lr,
            "reward": rmeta["reward_mean"], "format_reward": rmeta["format_reward_mean"],
            "frac_groups_with_signal": rmeta["frac_groups_with_signal"],
            "entropy": stats["entropy_sum"] / stats["tokens"],
            "response_tokens": sum(resp_lens) / len(resp_lens),
            "response_tokens_correct": sum(len_correct) / len(len_correct) if len_correct else None,
            "response_tokens_wrong": sum(len_wrong) / len(len_wrong) if len_wrong else None,
            "frac_truncated": sum(r.finish_reason == "length" for r in rollouts) / rollout_batch,
            "clip_fraction": stats["clip_sum"] / stats["tokens"] if args.loss_type == "grpo_clip" else None,
            "loss": stats["loss"], "grad_norm": max(stats["grad_norms"]),
            "gen_seconds": round(t_gen, 1), "train_seconds": round(t_train, 1),
            "step_seconds": round(time.time() - t0, 1),
        })
        if step % 10 == 1:  # keep a few raw rollouts for inspection
            with samples_path.open("a") as f:
                for i in range(0, rollout_batch, args.group_size * 4):
                    f.write(json.dumps({"step": step, "prompt_question": questions[i // args.group_size].question,
                                        "ground_truth": gts[i], "response": responses[i],
                                        "reward": raw_rewards[i].item()}) + "\n")
        if step % args.eval_every == 0 or step == args.n_steps:
            run_eval(step)
        if step % args.save_every == 0 or step == args.n_steps:
            save_training_state(state_path, model, opt, step)
    save_merged(model, tok, out / "final")
    print("saved", out / "final")


if __name__ == "__main__":
    main()
