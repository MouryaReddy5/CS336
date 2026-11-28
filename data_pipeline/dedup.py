"""Deduplication: exact line dedup, and fuzzy document dedup with MinHash + LSH.

Exact line dedup
    Count every line (by a 16-byte hash) across the whole corpus, then rewrite each
    document keeping only lines whose count is 1. Every copy of a repeated line goes,
    including the first; that is what removes boilerplate such as cookie notices and
    navigation menus that recur across pages of a site. Blank lines are the one
    exception: they are always kept (runs collapsed to one), because the empty line is
    the most repeated "line" of all and removing it would delete every paragraph break.

MinHash + LSH (Broder, 1997; Leskovec et al., *Mining of Massive Datasets*, ch. 3)
    1. Normalize text (Unicode NFD, drop accents, lowercase, punctuation -> space,
       collapse whitespace) and take the set of word n-grams.
    2. MinHash signature: for k hash functions h_i, sig_i = min over n-grams of h_i(g).
       For two sets A, B, P[sig_i(A) == sig_i(B)] = Jaccard(A, B).
    3. LSH: split the signature into b bands of r = k / b rows. Two documents become a
       candidate pair if they agree on all r rows of at least one band, which happens with
       probability 1 - (1 - J^r)^b, an S-curve in J with its steepest point near
       (1/b)^(1/r).
    4. Candidates are verified with the exact Jaccard similarity of their n-gram sets,
       pairs above the threshold are joined with union-find, and one document per
       cluster is kept.

The hash family is h_i(x) = (a_i * x + b_i) mod p with p = 2^31 - 1 (Carter & Wegman,
1979), applied on top of a 32-bit CRC of each n-gram. Everything is NumPy, no datasketch.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import unicodedata
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np

# ---------------------------------------------------------------- exact line dedup


def _line_key(line: str) -> bytes:
    return hashlib.blake2b(line.encode("utf-8", "surrogatepass"), digest_size=16).digest()


def _lines(doc: str) -> list[str]:
    # split on "\n" only, so "\r" or other characters inside a line are kept verbatim
    return doc.split("\n")


_BLANK_RUN = re.compile(r"\n(?:[ \t\r\f\v]*\n)+")


def _countable(line: str) -> bool:
    return bool(line.strip())


def line_counts(docs: Iterable[str]) -> Counter:
    counts: Counter = Counter()
    for doc in docs:
        counts.update(_line_key(l) for l in _lines(doc) if _countable(l))
    return counts


def remove_repeated_lines(doc: str, counts: Counter) -> str:
    kept = "\n".join(l for l in _lines(doc) if not _countable(l) or counts[_line_key(l)] == 1)
    return _BLANK_RUN.sub("\n\n", kept).strip("\n")


def exact_line_dedup(docs: list[str]) -> list[str]:
    counts = line_counts(docs)
    return [remove_repeated_lines(d, counts) for d in docs]


def exact_line_deduplication(input_files: list[os.PathLike], output_directory: os.PathLike) -> None:
    """File-level interface from the assignment: each input file is one document; each
    output file has the same name with repeated lines removed. Two passes, so only the
    line counts (not the corpus) are held in memory."""
    counts: Counter = Counter()
    for path in input_files:
        with open(path, encoding="utf-8") as f:
            counts.update(_line_key(l) for l in _lines(f.read()) if _countable(l))
    os.makedirs(output_directory, exist_ok=True)
    for path in input_files:
        with open(path, encoding="utf-8") as f:
            out = remove_repeated_lines(f.read(), counts)
        with open(os.path.join(output_directory, os.path.basename(path)), "w", encoding="utf-8") as f:
            f.write(out)


# ---------------------------------------------------------------- MinHash + LSH

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")
MERSENNE_P = (1 << 31) - 1


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))  # strip accents
    text = _PUNCT.sub(" ", text.lower())
    return _WS.sub(" ", text).strip()


def ngram_set(text: str, n: int) -> set[int]:
    """32-bit hashes of the word n-grams of the normalized text. A document shorter than n
    words contributes its whole text as a single "n-gram", so it can still match."""
    words = normalize(text).split(" ")
    if len(words) < n:
        grams = [" ".join(words)]
    else:
        grams = (" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
    return {zlib.crc32(g.encode("utf-8", "surrogatepass")) for g in grams}


class MinHasher:
    def __init__(self, num_hashes: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        # a in [1, p), b in [0, p); x < 2^32 is reduced mod p first, so a*x + b < 2^63
        self.a = rng.integers(1, MERSENNE_P, size=num_hashes, dtype=np.uint64)
        self.b = rng.integers(0, MERSENNE_P, size=num_hashes, dtype=np.uint64)

    def signature(self, grams: set[int]) -> np.ndarray:
        if not grams:
            return np.full(len(self.a), MERSENNE_P, dtype=np.uint64)  # empty set: never matches by chance
        x = np.fromiter(grams, dtype=np.uint64, count=len(grams)) % np.uint64(MERSENNE_P)
        h = (self.a[:, None] * x[None, :] + self.b[:, None]) % np.uint64(MERSENNE_P)
        return h.min(axis=1)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]  # path halving
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def minhash_dedup(docs: list[str], num_hashes: int = 100, num_bands: int = 10, ngrams: int = 5,
                  jaccard_threshold: float = 0.8, seed: int = 0) -> tuple[list[int], dict]:
    """Return (indices of documents to keep, stats). From each cluster of near-duplicates a
    random member is kept (seeded), as the assignment specifies."""
    assert num_hashes % num_bands == 0, "num_hashes must be divisible by num_bands"
    r = num_hashes // num_bands
    hasher = MinHasher(num_hashes, seed)
    sets = [ngram_set(d, ngrams) for d in docs]
    sigs = np.stack([hasher.signature(s) for s in sets]) if docs else np.zeros((0, num_hashes), np.uint64)

    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i in range(len(docs)):
        if not sets[i]:
            continue
        for band in range(num_bands):
            buckets[(band, sigs[i, band * r : (band + 1) * r].tobytes())].append(i)

    # Verify candidate pairs bucket by bucket. A pair already in the same cluster is
    # skipped (so a bucket of m identical pages costs ~m Jaccard computations, not m^2/2),
    # and a pair that failed verification is remembered so another band doesn't redo it.
    uf = _UnionFind(len(docs))
    checked: set[tuple[int, int]] = set()
    candidates, verified = 0, 0
    for members in buckets.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                i, j = members[x], members[y]
                candidates += 1
                if uf.find(i) == uf.find(j) or (i, j) in checked:
                    continue
                checked.add((i, j))
                if jaccard(sets[i], sets[j]) >= jaccard_threshold:
                    uf.union(i, j)
                    verified += 1

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(len(docs)):
        clusters[uf.find(i)].append(i)
    rnd = random.Random(seed)
    keep = sorted(m[0] if len(m) == 1 else rnd.choice(m) for m in clusters.values())
    dup_clusters = [m for m in clusters.values() if len(m) > 1]
    stats = {"docs": len(docs), "candidate_pairs_incl_repeats": candidates, "jaccard_computed": len(checked),
             "merges": verified,
             "duplicate_clusters": len(dup_clusters), "docs_in_duplicate_clusters": sum(map(len, dup_clusters)),
             "removed": len(docs) - len(keep)}
    return keep, stats


def minhash_deduplication(input_files: list[os.PathLike], num_hashes: int, num_bands: int, ngrams: int,
                          jaccard_threshold: float, output_directory: os.PathLike) -> None:
    """File-level interface from the assignment: copy the kept files to output_directory."""
    docs = [open(p, encoding="utf-8").read() for p in input_files]
    keep, _ = minhash_dedup(docs, num_hashes, num_bands, ngrams, jaccard_threshold)
    os.makedirs(output_directory, exist_ok=True)
    for i in keep:
        with open(os.path.join(output_directory, os.path.basename(input_files[i])), "w", encoding="utf-8") as f:
            f.write(docs[i])


def lsh_candidate_probability(j: float, num_hashes: int, num_bands: int) -> float:
    r = num_hashes // num_bands
    return 1 - (1 - j**r) ** num_bands
