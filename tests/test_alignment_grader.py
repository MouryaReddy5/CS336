from fractions import Fraction

import pytest

from alignment.grader import (
    answers_match,
    extract_r1_answer,
    gsm8k_fewshot_reward_fn,
    parse_ground_truth,
    parse_number,
    r1_zero_reward_fn,
)


@pytest.mark.parametrize(
    "answer, gt",
    [
        ("18", "18"),
        (" 18 ", "18"),
        ("18.", "18"),  # sentence-final period
        ("18.0", "18"),
        ("18.00", "18"),
        ("$18", "18"),
        ("\\$18", "18"),
        ("$18.00", "18"),
        ("18 dollars", "18"),
        ("He has 18 apples.", "18"),
        ("1,080", "1080"),
        ("$1,080", "1080"),
        ("1{,}080", "1080"),
        ("1080", "1,080"),  # ground truth written with a separator
        ("109,200,000", "109200000"),
        ("25%", "25"),
        ("25\\%", "25"),
        ("\\boxed{18}", "18"),
        ("The answer is \\boxed{1,080}.", "1080"),
        ("\\text{18 dollars}", "18"),
        ("18 \\text{ apples}", "18"),
        ("36/2", "18"),
        ("\\frac{36}{2}", "18"),
        ("\\dfrac{36}{2}", "18"),
        ("-5", "-5"),
        ("- 5", "-5"),
        ("x = 18", "18"),
        ("5 + 13 = 18", "18"),
        ("2 * 9 = $18", "18"),
        (".5", Fraction(1, 2)),
        ("0.50", Fraction(1, 2)),
    ],
)
def test_answers_that_match(answer, gt):
    assert answers_match(answer, gt)


@pytest.mark.parametrize(
    "answer, gt",
    [
        ("17", "18"),
        ("", "18"),
        ("eighteen", "18"),  # number words are not parsed
        ("16 or 18", "18"),  # hedging between two numbers earns nothing
        ("1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18", "18"),
        ("18 + 0", "18"),  # an unevaluated expression is not an answer
        ("18.5", "18"),
        ("180", "18"),
        ("1.8", "18"),
        ("1,8", "18"),  # not a valid thousands separator -> two numbers
        ("5 = 18 - 13", "18"),  # right-hand side has two numbers
        ("3/0", "0"),
        ("0.5", "1"),
    ],
)
def test_answers_that_do_not_match(answer, gt):
    assert not answers_match(answer, gt)


def test_parse_number_edge_cases():
    assert parse_number("3/0") is None
    assert parse_number("no number here") is None
    assert parse_number("-1,234.5") == Fraction(-12345, 10)
    assert parse_number("1 1/2") is None  # mixed numbers are two numbers; not in GSM8K answers


def test_parse_ground_truth():
    assert parse_ground_truth("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 72") == 72
    assert parse_ground_truth("...\n#### 1,080") == 1080
    assert parse_ground_truth("...\n#### -3") == -3


def test_r1_zero_format_and_answer():
    good = " 2 + 2 = 4 </think> <answer> 4 </answer>"
    assert r1_zero_reward_fn(good, "4") == {"format_reward": 1.0, "answer_reward": 1.0, "reward": 1.0}
    # Correct format, wrong answer: format reward but no reward.
    assert r1_zero_reward_fn(" ... </think> <answer> 5 </answer>", "4") == {
        "format_reward": 1.0,
        "answer_reward": 0.0,
        "reward": 0.0,
    }
    # Whitespace between the tags is accepted.
    assert r1_zero_reward_fn(" ... </think>\n<answer>4</answer>", "4")["reward"] == 1.0


@pytest.mark.parametrize(
    "response",
    [
        " 2 + 2 = 4 <answer> 4 </answer>",  # no </think>
        " 2 + 2 = 4 </think> 4",  # no answer tags
        " 2 + 2 = 4 </think> <answer> 4",  # unclosed answer (e.g. hit max tokens)
        " 2 + 2 = 4 </think> so <answer> 4 </answer>",  # text between the tags
        " The answer is 4.",
    ],
)
def test_r1_zero_bad_format_gets_nothing(response):
    assert r1_zero_reward_fn(response, "4") == {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}


def test_r1_zero_uses_last_answer_block():
    # Small models often repeat "</think> <think>"; the last well-formed block counts.
    response = " a </think> <answer> 3 </answer> b </think> <answer> 4 </answer>"
    assert extract_r1_answer(response) == " 4 "
    assert r1_zero_reward_fn(response, "4")["reward"] == 1.0


def test_fewshot_reward():
    assert gsm8k_fewshot_reward_fn("She earns 12 * 5 = $60.\n#### 60", "60")["reward"] == 1.0
    assert gsm8k_fewshot_reward_fn("She earns 12 * 5 = $60.\n#### 60\n\nQuestion:", "60")["reward"] == 1.0
    assert gsm8k_fewshot_reward_fn("She earns $60.", "60") == {
        "format_reward": 0.0,
        "answer_reward": 0.0,
        "reward": 0.0,
    }
    assert gsm8k_fewshot_reward_fn("#### 61", "60")["format_reward"] == 1.0
