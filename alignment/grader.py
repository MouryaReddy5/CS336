"""Rewards and answer grading for GSM8K.

Two reward functions are defined:

* ``r1_zero_reward_fn`` for the ``<think> ... </think> <answer> ... </answer>``
  format used in training and evaluation (assignment section 3).
* ``gsm8k_fewshot_reward_fn`` for the plain few-shot baseline, where answers
  end with ``#### <number>`` as in GSM8K's own solutions.

Both return ``{"format_reward", "answer_reward", "reward"}`` floats, like the
course's ``r1_zero_reward_fn``.

Grading rule. Every GSM8K ground truth is an integer (some written with
thousands separators, e.g. ``1,080``). A model answer is accepted when, after
light normalisation, it contains exactly one number and that number equals the
ground truth exactly (compared as ``fractions.Fraction``, so ``18.00``,
``36/2`` and ``\\frac{36}{2}`` all equal 18). Requiring *exactly one* number is
deliberate: it lets "18 dollars" or "$18" pass, but an answer that lists
several candidates ("16 or 18", "1 2 3 ... 100") fails, so the policy cannot
earn reward by hedging. If the answer is an equation ("5 + 13 = 18"), only the
text after the last ``=`` is graded.
"""

from __future__ import annotations

import re
from fractions import Fraction

# One number: optional sign, digits with optional thousands separators, optional
# decimal part; or a bare decimal like ".5". A thousands separator is only
# recognised as comma + exactly three digits, so "1,2" is two numbers.
_NUM = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+"
# A number optionally followed by "/ number" (a fraction like 3/4).
_NUM_OR_FRAC_RE = re.compile(rf"({_NUM})(?:\s*/\s*({_NUM}))?")
_LATEX_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_TEXT_RE = re.compile(r"\\(?:text|textbf|mathrm|mbox)\s*\{([^{}]*)\}")


def _strip_boxed(s: str) -> str:
    """Return the contents of the last ``\\boxed{...}`` (brace-balanced), or ``s``."""
    start = s.rfind("\\boxed")
    if start == -1:
        return s
    i = s.find("{", start)
    if i == -1:
        return s
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1 : j]
    return s  # unbalanced braces: leave as is


def normalize_answer_text(s: str) -> str:
    """Remove formatting that never changes the value of a GSM8K answer."""
    s = _strip_boxed(s.strip())
    s = _TEXT_RE.sub(r" \1 ", s)  # \text{ dollars} -> " dollars "
    s = _LATEX_FRAC_RE.sub(r"(\1)/(\2)", s)
    s = s.replace("{,}", ",")  # LaTeX thousands separator 1{,}000
    for token in ("\\$", "$", "\\%", "%", "\\!", "\\,", "\\;", "\\left", "\\right"):
        s = s.replace(token, " ")
    s = s.replace("(", " ").replace(")", " ")
    # Grade only the right-hand side of an equation such as "5 + 13 = 18".
    if "=" in s:
        s = s.rsplit("=", 1)[1]
    # A minus sign followed by a space ("- 5") is still a negative number, but
    # a hyphen between words or numbers ("2-3") is not touched by this rule.
    s = re.sub(r"(^|\s)-\s+(?=\d)", r"\1-", s)
    return s.strip()


def _to_fraction(num: str) -> Fraction:
    return Fraction(num.replace(",", ""))


def parse_number(s: str) -> Fraction | None:
    """Parse the single number in an answer string, or return None.

    Returns None if there is no number, more than one number, or a fraction
    with a zero denominator.
    """
    s = normalize_answer_text(s)
    # The decimal part in _NUM needs at least one digit after the point, so a
    # sentence-final period ("18.") is not taken as part of the number.
    matches = list(_NUM_OR_FRAC_RE.finditer(s))
    if len(matches) != 1:
        return None
    m = matches[0]
    value = _to_fraction(m.group(1))
    if m.group(2) is not None:
        denom = _to_fraction(m.group(2))
        if denom == 0:
            return None
        value = value / denom
    return value


def parse_ground_truth(answer_field: str) -> Fraction:
    """GSM8K ``answer`` field ("...reasoning...\\n#### 1,080") -> Fraction(1080)."""
    gt = answer_field.split("####")[-1].strip()
    return _to_fraction(gt)


def answers_match(model_answer: str, ground_truth: str | int | Fraction) -> bool:
    """True iff the model answer contains exactly one number equal to the ground truth."""
    if not isinstance(ground_truth, Fraction):
        ground_truth = _to_fraction(str(ground_truth))
    value = parse_number(model_answer)
    return value is not None and value == ground_truth


# The format check follows the course grader: the response must contain
# "</think> <answer>" and a closing "</answer>". The course requires exactly
# one space between the tags; we also accept a newline or no space, since that
# is not a meaningful difference in format.
_R1_FORMAT_RE = re.compile(r"</think>\s*<answer>(.*?)</answer>", re.DOTALL)


def extract_r1_answer(response: str) -> str | None:
    """Return the text inside the answer tag that follows ``</think>``, or None if malformed."""
    m = None
    for m in _R1_FORMAT_RE.finditer(response):
        pass  # keep the last match
    if m is None:
        return None
    return m.group(1)


def r1_zero_reward_fn(response: str, ground_truth: str | int | Fraction) -> dict[str, float]:
    """Reward for the r1_zero format.

    As in the course grader, a well-formatted but wrong answer gets
    format_reward 1 and reward 0: format alone earns nothing, so the policy
    can't hack the reward by emitting tags around garbage.
    """
    answer = extract_r1_answer(response)
    if answer is None:
        return {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}
    correct = answers_match(answer, ground_truth)
    return {"format_reward": 1.0, "answer_reward": float(correct), "reward": float(correct)}


_FEWSHOT_ANSWER_RE = re.compile(r"####\s*([^\n]*)")


def gsm8k_fewshot_reward_fn(response: str, ground_truth: str | int | Fraction) -> dict[str, float]:
    """Reward for the plain few-shot baseline: the answer follows ``####``.

    This mirrors lm-evaluation-harness's GSM8K "strict-match", except that our
    number normalisation is used for the comparison.
    """
    m = _FEWSHOT_ANSWER_RE.search(response)
    if m is None:
        return {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}
    correct = answers_match(m.group(1), ground_truth)
    return {"format_reward": 1.0, "answer_reward": float(correct), "reward": float(correct)}
