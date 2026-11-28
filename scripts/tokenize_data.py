"""Encode a text file into a flat array of uint16 token ids (np.save format), in parallel.

    python scripts/tokenize_data.py data/TinyStoriesV2-GPT4-train.txt runs/tok runs/train.npy
"""
import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from minilm.bpe import find_chunk_boundaries
from minilm.tokenizer import Tokenizer

SPECIAL = ["<|endoftext|>"]
_tok = None


def _init(tok_dir):
    global _tok
    _tok = Tokenizer.from_files(f"{tok_dir}/vocab.json", f"{tok_dir}/merges.json", SPECIAL)


def _encode(args):
    path, s, e = args
    with open(path, "rb") as f:
        f.seek(s)
        text = f.read(e - s).decode("utf-8", errors="ignore")
    return np.array(_tok.encode(text), dtype=np.uint16)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("tok_dir")
    ap.add_argument("out")
    a = ap.parse_args()
    t = time.time()
    # chunks are cut at <|endoftext|>, which is a hard boundary for the tokenizer,
    # so encoding chunks independently gives exactly the same ids as one big encode
    bounds = find_chunk_boundaries(a.input, (os.cpu_count() or 1) * 8, SPECIAL[0].encode())
    jobs = [(a.input, s, e) for s, e in zip(bounds, bounds[1:])]
    with Pool(initializer=_init, initargs=(a.tok_dir,)) as pool:
        parts = pool.map(_encode, jobs)
    ids = np.concatenate(parts)
    np.save(a.out, ids)
    mb = os.path.getsize(a.input) / 1e6
    print(f"{len(ids):,} tokens from {mb:.0f} MB in {time.time() - t:.0f}s "
          f"({os.path.getsize(a.input) / len(ids):.2f} bytes/token)")
