"""Evaluation: generate for a list of GSM8K examples and grade the responses."""

from __future__ import annotations

from collections import Counter

from alignment.data import (
    FEWSHOT_STOP,
    R1_ZERO_STOP,
    Example,
    fewshot_exemplars,
    fewshot_prompt,
    r1_zero_prompt,
)
from alignment.grader import gsm8k_fewshot_reward_fn, r1_zero_reward_fn


def build_prompts(examples: list[Example], prompt_kind: str) -> tuple[list[str], list[str], callable]:
    """Return (prompts, stop strings, reward_fn) for ``r1_zero`` or ``fewshot``."""
    if prompt_kind == "r1_zero":
        return [r1_zero_prompt(ex.question) for ex in examples], R1_ZERO_STOP, r1_zero_reward_fn
    if prompt_kind == "fewshot":
        shots = fewshot_exemplars()
        return [fewshot_prompt(ex.question, shots) for ex in examples], FEWSHOT_STOP, gsm8k_fewshot_reward_fn
    raise ValueError(prompt_kind)


def evaluate(generator, examples: list[Example], prompt_kind: str = "r1_zero", max_tokens: int = 512,
             batch_size: int = 128) -> tuple[dict, list[dict]]:
    """Greedy-decode every example and grade it.

    Each response falls in exactly one of three buckets, as in assignment
    section 3: correct (format 1, answer 1), wrong answer with good format
    (format 1, answer 0), and bad format (format 0).
    """
    prompts, stop, reward_fn = build_prompts(examples, prompt_kind)
    gens = generator.generate(prompts, max_tokens=max_tokens, temperature=0.0, stop=stop, batch_size=batch_size)
    records = []
    for ex, g in zip(examples, gens):
        r = reward_fn(g.text, ex.answer)
        records.append({
            "index": ex.index, "question": ex.question, "ground_truth": ex.answer, "response": g.text,
            "num_tokens": g.num_tokens, "finish_reason": g.finish_reason, **r,
        })
    n = len(records)
    correct = sum(r["answer_reward"] == 1.0 for r in records)
    good_format = sum(r["format_reward"] == 1.0 for r in records)
    metrics = {
        "n": n,
        "accuracy": correct / n,
        "format_rate": good_format / n,
        "counts": {
            "correct": correct,
            "wrong_answer_good_format": good_format - correct,
            "bad_format": n - good_format,
        },
        "mean_response_tokens": sum(r["num_tokens"] for r in records) / n,
        "finish_reasons": dict(Counter(r["finish_reason"] for r in records)),
    }
    return metrics, records
