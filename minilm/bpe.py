"""Byte-level BPE training.

Algorithm (Sennrich et al., 2016; byte-level variant from GPT-2):

1. Split the corpus on special tokens, so no merge can cross a document boundary.
2. Pre-tokenize each piece with the GPT-2 regex and count how often every pre-token
   occurs. This runs in parallel over chunks of the file that end on a special token.
3. Start from the 256 single bytes. Repeatedly merge the most frequent adjacent pair,
   breaking ties by preferring the lexicographically greater pair of byte strings.

The naive version recounts every pair after every merge. Here pair counts are
updated incrementally: only words containing the merged pair change, and an index from
pair -> words finds them. A max-heap with lazy deletion picks the best pair in
O(log n) instead of scanning all pairs.
"""

from __future__ import annotations

import heapq
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

import regex

# GPT-2 pre-tokenizer: contractions, letter runs, number runs, punctuation runs, whitespace.
PAT = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def split_on_specials(text: str, special_tokens: list[str]) -> list[str]:
    """Split text into the pieces between special tokens (special tokens themselves dropped)."""
    if not special_tokens:
        return [text]
    pattern = "|".join(regex.escape(s) for s in sorted(special_tokens, key=len, reverse=True))
    return regex.split(pattern, text)


def find_chunk_boundaries(path: str | os.PathLike, n_chunks: int, split_token: bytes) -> list[int]:
    """Byte offsets that cut the file into ~n_chunks pieces, each cut placed at the start of
    `split_token` so that no document is split across two workers."""
    size = os.path.getsize(path)
    approx = [i * size // n_chunks for i in range(n_chunks + 1)]
    bounds = [0]
    with open(path, "rb") as f:
        for guess in approx[1:-1]:
            f.seek(guess)
            pos = guess
            while True:
                block = f.read(1 << 16)
                if not block:
                    pos = size
                    break
                hit = block.find(split_token)
                if hit != -1:
                    pos += hit
                    break
                # step back so a token straddling two blocks is still found
                pos += len(block) - len(split_token) + 1
                f.seek(pos)
            bounds.append(pos)
    bounds.append(size)
    return sorted(set(bounds))


def count_pretokens(text: str, special_tokens: list[str]) -> Counter[bytes]:
    counts: Counter[bytes] = Counter()
    for piece in split_on_specials(text, special_tokens):
        for m in PAT.finditer(piece):
            counts[m.group().encode("utf-8")] += 1
    return counts


def _count_chunk(args) -> Counter[bytes]:
    path, start, end, special_tokens = args
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")
    return count_pretokens(text, special_tokens)


class _Desc:
    """Heap key that sorts larger (count, pair) first, so heapq (a min-heap) pops the max."""

    __slots__ = ("key",)

    def __init__(self, key):
        self.key = key

    def __lt__(self, other):
        return self.key > other.key


def train_bpe_from_counts(
    word_counts: dict[bytes, int], vocab_size: int, special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for s in special_tokens:
        vocab[len(vocab)] = s.encode("utf-8")
    n_merges = vocab_size - len(vocab)
    if n_merges < 0:
        raise ValueError("vocab_size is smaller than 256 bytes + special tokens")

    words: list[list[int]] = [list(w) for w in word_counts]
    freqs: list[int] = list(word_counts.values())
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        f = freqs[wi]
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            where[p].add(wi)

    heap = [(_Desc((c, (vocab[p[0]], vocab[p[1]]))), p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[bytes, bytes]] = []
    for _ in range(n_merges):
        best = None
        while heap:
            key, p = heapq.heappop(heap)
            c = key.key[0]
            if c > 0 and pair_counts.get(p, 0) == c:  # skip stale heap entries
                best = p
                break
        if best is None:
            break  # nothing left to merge
        a, b = best
        new_id = len(vocab)
        vocab[new_id] = vocab[a] + vocab[b]
        merges.append((vocab[a], vocab[b]))

        touched: set[tuple[int, int]] = set()
        for wi in list(where[best]):
            w, f = words[wi], freqs[wi]
            if len(w) < 2:
                continue
            # remove this word's old pairs, merge, then add its new pairs
            for p in zip(w, w[1:]):
                pair_counts[p] -= f
                touched.add(p)
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            words[wi] = out
            for p in zip(out, out[1:]):
                pair_counts[p] += f
                where[p].add(wi)
                touched.add(p)
        del where[best]
        pair_counts.pop(best, None)
        for p in touched:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (_Desc((c, (vocab[p[0]], vocab[p[1]]))), p))
            else:
                pair_counts.pop(p, None)
    return vocab, merges


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_processes: int | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE tokenizer.

    Returns `vocab` (id -> bytes) and `merges` (in the order they were learned).
    Ids 0-255 are the raw bytes, then the special tokens, then one id per merge.
    """
    num_processes = num_processes or os.cpu_count() or 1
    split = (special_tokens[0] if special_tokens else "\n").encode("utf-8")
    bounds = find_chunk_boundaries(input_path, num_processes * 4, split)
    jobs = [(str(input_path), s, e, special_tokens) for s, e in zip(bounds, bounds[1:])]
    counts: Counter[bytes] = Counter()
    if num_processes == 1:
        for j in jobs:
            counts.update(_count_chunk(j))
    else:
        with Pool(num_processes) as pool:
            for c in pool.imap_unordered(_count_chunk, jobs):
                counts.update(c)
    return train_bpe_from_counts(counts, vocab_size, special_tokens)
