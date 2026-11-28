"""Byte-level BPE tokenizer: encode text with a learned vocabulary and merge list."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator

import regex

from .bpe import PAT


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.special_tokens = list(special_tokens or [])
        # make sure every special token has an id
        for s in self.special_tokens:
            b = s.encode("utf-8")
            if b not in self.vocab.values():
                self.vocab[len(self.vocab)] = b
        self.id_of = {b: i for i, b in self.vocab.items()}
        # merge rank: earlier merges are applied first, exactly as in training
        self.rank = {pair: i for i, pair in enumerate(merges)}
        self.special_re = None
        if self.special_tokens:
            # longest first, so overlapping specials like "<|eot|><|eot|>" match greedily
            alts = "|".join(regex.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True))
            self.special_re = regex.compile(f"({alts})")
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ io
    @classmethod
    def from_files(cls, vocab_path: str, merges_path: str, special_tokens: list[str] | None = None) -> Tokenizer:
        """Load the JSON files written by `save` (bytes stored as latin-1 strings, which is lossless)."""
        with open(vocab_path, encoding="utf-8") as f:
            vocab = {int(i): s.encode("latin-1") for i, s in json.load(f).items()}
        with open(merges_path, encoding="utf-8") as f:
            merges = [(a.encode("latin-1"), b.encode("latin-1")) for a, b in json.load(f)]
        return cls(vocab, merges, special_tokens)

    def save(self, vocab_path: str, merges_path: str) -> None:
        merges = sorted(self.rank, key=self.rank.get)
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump({i: b.decode("latin-1") for i, b in self.vocab.items()}, f)
        with open(merges_path, "w", encoding="utf-8") as f:
            json.dump([[a.decode("latin-1"), b.decode("latin-1")] for a, b in merges], f)

    # ------------------------------------------------------------------ encoding
    def _bpe(self, pretoken: str) -> list[int]:
        hit = self._cache.get(pretoken)
        if hit is not None:
            return hit
        parts = [bytes([b]) for b in pretoken.encode("utf-8")]
        while len(parts) > 1:
            # find the adjacent pair with the lowest merge rank
            best, best_rank = -1, None
            for i in range(len(parts) - 1):
                r = self.rank.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best < 0:
                break
            a, b = parts[best], parts[best + 1]
            merged, i = [], 0
            while i < len(parts):
                if i + 1 < len(parts) and parts[i] == a and parts[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        ids = [self.id_of[p] for p in parts]
        if len(self._cache) < 200_000:
            self._cache[pretoken] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        pieces = self.special_re.split(text) if self.special_re else [text]
        for piece in pieces:
            if not piece:
                continue
            if piece in self.special_tokens:
                out.append(self.id_of[piece.encode("utf-8")])
                continue
            for m in PAT.finditer(piece):
                out.extend(self._bpe(m.group()))
        return out

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode an iterable of strings (e.g. a file object) with constant memory.

        Encoding line by line would NOT be exact: the regex can match runs of whitespace that
        span lines ("\\n\\n" is one pre-token). So text is buffered and only flushed at points
        where the result cannot change: after a special token (a hard boundary), or, for long
        stretches without one, before the last regex match in the buffer (every earlier
        match is already decided, because the matcher only looks one character ahead).
        """
        buf = ""
        for chunk in iterable:
            buf += chunk
            if self.special_re is not None:
                last = None
                for last in self.special_re.finditer(buf):
                    pass
                if last is not None:
                    yield from self.encode(buf[: last.end()])
                    buf = buf[last.end():]
            if len(buf) > (1 << 20):
                # cut at a regex match boundary, far enough from the end that a special
                # token arriving in the next chunk can't be split
                limit = len(buf) - max((len(s) for s in self.special_tokens), default=0) - 1
                cut = 0
                for m in PAT.finditer(buf):
                    if m.start() > limit:
                        break
                    cut = m.start()
                if cut > 0:
                    yield from self.encode(buf[:cut])
                    buf = buf[cut:]
        if buf:
            yield from self.encode(buf)

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")
