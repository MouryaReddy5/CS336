"""Evaluate a model on GSM8K with greedy decoding.

    python scripts/alignment_eval.py --model Qwen/Qwen2.5-0.5B --prompt r1_zero --name base_r1_zero
    python scripts/alignment_eval.py --model runs/alignment_grpo/final --name grpo

Writes the metrics and a few example responses to alignment/results/<name>.json
and every response to runs/alignment_eval/<name>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from alignment.data import load_gsm8k
from alignment.evaluate import evaluate
from alignment.generation import MLXGenerator
from alignment.policy import limit_memory

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF hub id or a directory saved by the training scripts")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--prompt", default="r1_zero", choices=["r1_zero", "fewshot"])
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="only the first N examples (for quick checks)")
    args = ap.parse_args()

    limit_memory()
    examples = load_gsm8k(args.split)[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    gen = MLXGenerator(args.model, tok)
    t0 = time.time()
    metrics, records = evaluate(gen, examples, args.prompt, args.max_tokens)
    metrics["seconds"] = round(time.time() - t0, 1)
    metrics.update(model=args.model, split=args.split, prompt=args.prompt, max_tokens=args.max_tokens,
                   decoding="greedy")

    # A few examples of each outcome, in dataset order, for the README.
    samples = {}
    for bucket, pred in [
        ("correct", lambda r: r["reward"] == 1.0),
        ("wrong_answer_good_format", lambda r: r["format_reward"] == 1.0 and r["reward"] == 0.0),
        ("bad_format", lambda r: r["format_reward"] == 0.0),
    ]:
        samples[bucket] = [r for r in records if pred(r)][:3]

    out = REPO / "alignment" / "results" / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"metrics": metrics, "samples": samples}, indent=2) + "\n")
    full = REPO / "runs" / "alignment_eval" / f"{args.name}.jsonl"
    full.parent.mkdir(parents=True, exist_ok=True)
    with full.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
