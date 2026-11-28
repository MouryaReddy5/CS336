"""Gopher quality rules: each rule fires on a document built to violate only it."""
from data_pipeline.gopher import gopher_failures, gopher_quality_filter, gopher_stats

GOOD = " ".join(["The cat sat on the mat and looked at the dog with interest."] * 10)


def test_good_document_passes_all_rules():
    assert gopher_failures(GOOD, full=True) == []
    assert gopher_quality_filter(GOOD)


def test_word_count_bounds():
    assert "word_count" in gopher_failures("the cat sat with me " * 9)  # 45 words
    assert "word_count" not in gopher_failures("the cat sat with me " * 10)  # 50 words: boundary is kept
    assert "word_count" in gopher_failures("word " * 100_001)


def test_mean_word_length():
    assert "mean_word_len" in gopher_failures("a b " * 40)  # mean length 1
    assert "mean_word_len" in gopher_failures(("supercalifragilistic " * 60))  # mean length 20
    assert gopher_stats("abc abcde")["mean_word_len"] == 4


def test_ellipsis_lines():
    normal = ["This is a perfectly normal line of text here."]
    ok = "\n".join(normal * 7 + ["And then it trailed off..."] * 2)  # 2/9 = 22% -> kept
    assert gopher_stats(ok)["frac_lines_ellipsis"] == 2 / 9
    assert "ellipsis_lines" not in gopher_failures(ok)
    bad = "\n".join(normal * 4 + ["trailing…"] * 3)  # the one-character ellipsis counts too: 3/7
    assert gopher_stats(bad)["frac_lines_ellipsis"] == 3 / 7
    assert "ellipsis_lines" in gopher_failures(bad)


def test_alpha_words():
    numbers = " ".join(str(i) for i in range(30))
    text = GOOD[:200] + " " + numbers + " " + numbers
    s = gopher_stats(text)
    assert s["frac_words_alpha"] < 0.8
    assert "alpha_words" in gopher_failures(text)


def test_full_rules():
    assert "stop_words" in gopher_failures("lorem ipsum dolor sit amet " * 20, full=True)
    assert "stop_words" not in gopher_failures("lorem ipsum dolor sit amet " * 20)  # only with full=True
    bullets = "\n".join(["• the item with a description"] * 20)
    assert "bullet_lines" in gopher_failures(bullets, full=True)
    hashes = " ".join(["#tag the and"] * 30)
    assert "hash_ratio" in gopher_failures(hashes, full=True)
