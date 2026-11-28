"""GSM8K loading, splits and prompt formats.

Splits (all fixed by seed, so every script sees the same examples):

* ``train``: GSM8K train minus the validation questions (6,973 examples). Used
  for SFT targets and GRPO prompts.
* ``val``: 500 questions held out from GSM8K train (seed 0). Used for the
  periodic evaluations during training, so the test set is never looked at
  while choosing hyperparameters or checkpoints.
* ``test``: the full GSM8K test set (1,319 questions). Used only for the final
  numbers in the README.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from fractions import Fraction

from alignment.grader import parse_ground_truth

VAL_SIZE = 500
SPLIT_SEED = 0

# The r1_zero prompt from the course (alignment/prompts/r1_zero.prompt), which
# in turn follows DeepSeek-R1-Zero. The response is generated after "<think>".
R1_ZERO_PROMPT = (
    "A conversation between User and Assistant. The User asks a question, and the Assistant "
    "solves it. The Assistant first thinks about the reasoning process in the mind and then "
    "provides the User with the answer. The reasoning process is enclosed within <think> "
    "</think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think> <answer> answer here </answer>.\n"
    "User: {question}\n"
    "Assistant: <think>"
)
R1_ZERO_STOP = ["</answer>"]

# Plain few-shot baseline in GSM8K's own format ("... #### 72"). Generation
# stops when the model starts writing the next question.
FEWSHOT_STOP = ["\n\nQuestion:", "\nQuestion:"]
FEWSHOT_NUM_EXEMPLARS = 4  # the first four questions of our train split

_CALC_RE = re.compile(r"<<[^<>]*>>")


@dataclass(frozen=True)
class Example:
    question: str
    solution: str  # GSM8K reasoning with calculator annotations removed, no "#### ..." line
    answer: str  # ground truth as written in GSM8K, without thousands separators
    index: int  # index in the original HF split

    @property
    def answer_value(self) -> Fraction:
        return Fraction(self.answer)


def _clean_solution(answer_field: str) -> tuple[str, str]:
    """Split a GSM8K answer field into (reasoning, final answer).

    The "<<48/2=24>>" spans are calculator annotations that GSM8K's authors
    used to call a calculator; they are not natural text, so they are removed.
    """
    reasoning, final = answer_field.rsplit("####", 1)
    reasoning = _CALC_RE.sub("", reasoning).strip()
    final_value = parse_ground_truth(answer_field)
    assert final_value.denominator == 1, "every GSM8K answer is an integer"
    return reasoning, str(final_value.numerator)


def _to_examples(hf_split) -> list[Example]:
    out = []
    for i, row in enumerate(hf_split):
        reasoning, final = _clean_solution(row["answer"])
        out.append(Example(question=row["question"], solution=reasoning, answer=final, index=i))
    return out


def load_gsm8k(split: str) -> list[Example]:
    """Load one of ``train`` / ``val`` / ``test`` (see module docstring)."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    if split == "test":
        return _to_examples(ds["test"])
    full_train = _to_examples(ds["train"])
    rng = random.Random(SPLIT_SEED)
    val_idx = set(rng.sample(range(len(full_train)), VAL_SIZE))
    if split == "val":
        return [ex for ex in full_train if ex.index in val_idx]
    if split == "train":
        return [ex for ex in full_train if ex.index not in val_idx]
    if split == "full_train":
        return full_train
    raise ValueError(f"unknown split {split!r}")


def r1_zero_prompt(question: str) -> str:
    return R1_ZERO_PROMPT.format(question=question)


def r1_zero_sft_response(ex: Example) -> str:
    """SFT target in the r1_zero format: the reference solution as the reasoning.

    The prompt ends with "<think>", so the response starts right after it.
    """
    return f" {ex.solution} </think> <answer> {ex.answer} </answer>"


def fewshot_prompt(question: str, exemplars: list[Example]) -> str:
    parts = [f"Question: {ex.question}\nAnswer: {ex.solution}\n#### {ex.answer}\n\n" for ex in exemplars]
    parts.append(f"Question: {question}\nAnswer:")
    return "".join(parts)


def fewshot_exemplars() -> list[Example]:
    # Taken from our train split, so no exemplar is also a validation question.
    return load_gsm8k("train")[:FEWSHOT_NUM_EXEMPLARS]
