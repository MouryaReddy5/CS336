"""Exact line dedup and MinHash + LSH on synthetic near-duplicates."""
import random

import numpy as np
import pytest

from data_pipeline.dedup import (MinHasher, exact_line_dedup, exact_line_deduplication, jaccard,
                                 lsh_candidate_probability, minhash_dedup, minhash_deduplication, ngram_set, normalize)

rnd = random.Random(0)
VOCAB = [f"w{i}" for i in range(5000)]


def random_doc(n=300):
    return " ".join(rnd.choice(VOCAB) for _ in range(n))


def perturb(doc, frac):
    """Replace a fraction of words; for 5-gram sets this lowers Jaccard much faster than frac."""
    words = doc.split()
    for i in rnd.sample(range(len(words)), int(frac * len(words))):
        words[i] = rnd.choice(VOCAB)
    return " ".join(words)


def test_exact_line_dedup_removes_all_copies():
    docs = ["header\nunique a\nfooter", "header\nunique b\nfooter", "only me"]
    assert exact_line_dedup(docs) == ["unique a", "unique b", "only me"]


def test_exact_line_dedup_keeps_paragraph_breaks():
    docs = ["menu\n\npara one\n\nfooter", "menu\n\npara two\n\n\nmore\n\nfooter"]
    assert exact_line_dedup(docs) == ["para one", "para two\n\nmore"]


def test_exact_line_dedup_files(tmp_path):
    (tmp_path / "in").mkdir()
    for name, text in {"1.txt": "x\ny\nz", "2.txt": "y\nw"}.items():
        (tmp_path / "in" / name).write_text(text)
    exact_line_deduplication(sorted((tmp_path / "in").iterdir()), tmp_path / "out")
    assert (tmp_path / "out" / "1.txt").read_text() == "x\nz"
    assert (tmp_path / "out" / "2.txt").read_text() == "w"


def test_normalize():
    assert normalize("Héllo,   WORLD!\nCafé") == "hello world cafe"


def test_minhash_estimates_jaccard():
    """The fraction of equal signature entries estimates Jaccard (std. error ~0.01 here).

    The elements are random 32-bit values, like the CRC32 n-gram hashes the pipeline feeds
    in. (A linear hash family is not min-wise independent on structured inputs such as
    0, 1, 2, ...; on those the estimate is biased, which is why n-grams are CRC'd first.)"""
    h = MinHasher(2000, seed=1)
    vals = np.random.default_rng(0).choice(2**32, size=1500, replace=False).tolist()
    a, b = set(vals[:1000]), set(vals[500:])  # J = 500 / 1500 = 1/3
    est = np.mean(h.signature(a) == h.signature(b))
    assert abs(est - 1 / 3) < 0.035


def test_lsh_probability_curve():
    assert lsh_candidate_probability(0.9, 100, 10) > 0.98
    assert lsh_candidate_probability(0.3, 100, 10) < 0.01
    # 10 bands of 10 rows catch only ~2/3 of pairs at exactly J = 0.8; the pipeline uses
    # 20 bands of 6 rows, which moves the S-curve left (midpoint ~0.61)
    assert lsh_candidate_probability(0.8, 100, 10) < 0.7
    assert lsh_candidate_probability(0.8, 120, 20) > 0.99


def test_minhash_dedup_finds_planted_near_duplicates():
    originals = [random_doc() for _ in range(40)]
    near = [perturb(d, 0.01) for d in originals[:10]]          # ~95% 5-gram Jaccard: duplicates
    far = [perturb(d, 0.3) for d in originals[10:20]]          # ~ 15% Jaccard: distinct
    docs = originals + near + far
    for d, n in zip(originals[:10], near):
        assert jaccard(ngram_set(d, 5), ngram_set(n, 5)) > 0.8
    keep, stats = minhash_dedup(docs, num_hashes=100, num_bands=10, ngrams=5, jaccard_threshold=0.8)
    assert stats["duplicate_clusters"] == 10 and stats["removed"] == 10
    keep = set(keep)
    for k in range(10):  # exactly one of each (original, near-copy) pair survives
        assert (k in keep) != (40 + k in keep)
    for k in range(10, 20):  # the heavily edited copies are kept alongside their originals
        assert k in keep and 40 + k in keep
    assert all(k in keep for k in range(20, 40))


def test_minhash_dedup_clusters_are_transitive_and_formatting_insensitive():
    base = random_doc()
    copies = [base, base.upper(), base.replace(" ", "  \n"), base + "!!!"]
    keep, stats = minhash_dedup(copies + [random_doc()], 64, 16, 5, 0.9)
    assert stats["duplicate_clusters"] == 1 and len(keep) == 2


def test_minhash_files(tmp_path):
    d = random_doc()
    paths = []
    for i, text in enumerate([d, perturb(d, 0.005), random_doc()]):
        p = tmp_path / f"{i}.txt"
        p.write_text(text)
        paths.append(p)
    minhash_deduplication(paths, 100, 10, 5, 0.8, tmp_path / "out")
    assert len(list((tmp_path / "out").iterdir())) == 2


def test_bands_must_divide():
    with pytest.raises(AssertionError):
        minhash_dedup(["a"], 100, 7, 5, 0.8)
