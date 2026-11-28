"""Gopher quality rules (Rae et al., 2021, Appendix A.1.1).

The assignment asks for four of the paper's heuristics; they are the default. The paper
lists more, and ``full=True`` adds the ones that need no external resources:

assignment rules (a document is removed if any one fires)
  * fewer than 50 or more than 100,000 words
  * mean word length outside [3, 10] characters
  * more than 30% of lines end with an ellipsis ("..." or the single character "…")
  * fewer than 80% of words contain at least one alphabetic character

additional rules from the paper (full=True)
  * symbol-to-word ratio above 0.1 for "#" and for ellipses
  * more than 90% of lines start with a bullet point
  * fewer than 2 of the stop words {the, be, to, of, and, that, have, with}

"Words" are whitespace-separated tokens, as in the paper. Non-English text with no
spaces (Chinese, Japanese) has very few "words" and fails the length rule, which is one
reason these rules are only applied after English language identification.
"""

from __future__ import annotations

STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}
BULLETS = ("•", "●", "○", "■", "□", "▪", "▫", "*", "-", "–", "—", "‣", "⁃", "◦")


def gopher_stats(text: str) -> dict[str, float]:
    words = text.split()
    n = len(words)
    lines = [l for l in text.splitlines() if l.strip()]
    n_lines = max(len(lines), 1)
    ellipsis_lines = sum(l.rstrip().endswith(("...", "…")) for l in lines)
    bullet_lines = sum(l.lstrip().startswith(BULLETS) for l in lines)
    return {
        "words": n,
        "mean_word_len": sum(len(w) for w in words) / n if n else 0.0,
        "frac_lines_ellipsis": ellipsis_lines / n_lines,
        "frac_words_alpha": sum(any(c.isalpha() for c in w) for w in words) / n if n else 0.0,
        "hash_per_word": text.count("#") / n if n else 0.0,
        "ellipsis_per_word": (text.count("...") + text.count("…")) / n if n else 0.0,
        "frac_lines_bullet": bullet_lines / n_lines,
        "stop_words": len({w.lower().strip(".,;:!?\"'()") for w in words} & STOP_WORDS),
    }


def gopher_failures(text: str, full: bool = False) -> list[str]:
    """Names of the rules this document fails (empty list = keep)."""
    s = gopher_stats(text)
    fails = []
    if not 50 <= s["words"] <= 100_000:
        fails.append("word_count")
    if not 3 <= s["mean_word_len"] <= 10:
        fails.append("mean_word_len")
    if s["frac_lines_ellipsis"] > 0.3:
        fails.append("ellipsis_lines")
    if s["frac_words_alpha"] < 0.8:
        fails.append("alpha_words")
    if full:
        if s["hash_per_word"] > 0.1:
            fails.append("hash_ratio")
        if s["ellipsis_per_word"] > 0.1:
            fails.append("ellipsis_ratio")
        if s["frac_lines_bullet"] > 0.9:
            fails.append("bullet_lines")
        if s["stop_words"] < 2:
            fails.append("stop_words")
    return fails


def gopher_quality_filter(text: str, full: bool = False) -> bool:
    """True if the document passes (should be kept)."""
    return not gopher_failures(text, full)
