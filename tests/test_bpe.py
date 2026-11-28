"""BPE training: the fast incremental trainer must learn exactly the same merges as a
slow reference that recounts every pair from scratch after each merge."""
from collections import Counter

import pytest

from minilm.bpe import count_pretokens, find_chunk_boundaries, train_bpe, train_bpe_from_counts

SPECIAL = ["<|endoftext|>"]
CORPUS = (
    "low low low low low lower lower newest newest newest newest newest newest widest widest widest<|endoftext|>"
    "the cat sat on the mat. the dog sat on the log! 12345 numbers 678<|endoftext|>"
    "naïve café — résumé, emoji 🙂🙂 and   multiple   spaces\n\nnew paragraph\n<|endoftext|>"
) * 3


def reference_bpe(word_counts, vocab_size, specials):
    vocab = {i: bytes([i]) for i in range(256)}
    for s in specials:
        vocab[len(vocab)] = s.encode()
    words = {tuple(bytes([b]) for b in w): c for w, c in word_counts.items()}
    merges = []
    while len(vocab) < vocab_size:
        pairs = Counter()
        for w, c in words.items():
            for p in zip(w, w[1:]):
                pairs[p] += c
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))  # most frequent, ties -> greater pair
        merges.append(best)
        vocab[len(vocab)] = best[0] + best[1]
        new = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(w[i] + w[i + 1]); i += 2
                else:
                    out.append(w[i]); i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + c
        words = new
    return vocab, merges


@pytest.mark.parametrize("vocab_size", [270, 300, 400])
def test_matches_reference(vocab_size):
    counts = count_pretokens(CORPUS, SPECIAL)
    v1, m1 = train_bpe_from_counts(counts, vocab_size, SPECIAL)
    v2, m2 = reference_bpe(counts, vocab_size, SPECIAL)
    assert m1 == m2
    assert v1 == v2


def test_special_tokens_split_documents():
    # text on either side of a special token must never end up in the same pre-token
    counts = count_pretokens("cat<|endoftext|>dog<|endoftext|> sat", SPECIAL)
    assert counts == Counter({b"cat": 1, b"dog": 1, b" sat": 1})
    vocab, _ = train_bpe_from_counts(count_pretokens(CORPUS, SPECIAL), 400, SPECIAL)
    assert sum(b"endoftext" in t for t in vocab.values()) == 1  # only the special token itself


def test_vocab_layout():
    vocab, merges = train_bpe_from_counts(count_pretokens(CORPUS, SPECIAL), 300, SPECIAL)
    assert len(vocab) == 300
    assert all(vocab[i] == bytes([i]) for i in range(256))
    assert vocab[256] == b"<|endoftext|>"
    assert [vocab[257 + i] for i in range(len(merges))] == [a + b for a, b in merges]


def test_parallel_file_training_matches_in_memory(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text(CORPUS * 20, encoding="utf-8")
    v1, m1 = train_bpe(path, 350, SPECIAL, num_processes=4)
    v2, m2 = train_bpe_from_counts(count_pretokens(CORPUS * 20, SPECIAL), 350, SPECIAL)
    assert (v1, m1) == (v2, m2)


def test_chunk_boundaries_land_on_special_token(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text(CORPUS * 50, encoding="utf-8")
    data = path.read_bytes()
    bounds = find_chunk_boundaries(path, 8, b"<|endoftext|>")
    assert bounds[0] == 0 and bounds[-1] == len(data)
    for b in bounds[1:-1]:
        assert data[b:].startswith(b"<|endoftext|>")
