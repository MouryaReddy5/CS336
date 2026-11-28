"""Train a byte-level BPE tokenizer and save vocab/merges as JSON.

    python scripts/train_tokenizer.py data/TinyStoriesV2-GPT4-train.txt --vocab-size 10000 --out runs/tok
"""
import argparse
import os
import resource
import time

from minilm.bpe import train_bpe
from minilm.tokenizer import Tokenizer

# macOS starts worker processes with "spawn", which re-imports this file: the guard
# stops each worker from launching its own training run.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--vocab-size", type=int, default=10000)
    ap.add_argument("--special", nargs="*", default=["<|endoftext|>"])
    ap.add_argument("--out", default="runs/tok")
    ap.add_argument("--processes", type=int, default=None)
    a = ap.parse_args()

    t = time.time()
    vocab, merges = train_bpe(a.input, a.vocab_size, a.special, a.processes)
    secs = time.time() - t
    os.makedirs(a.out, exist_ok=True)
    Tokenizer(vocab, merges, a.special).save(f"{a.out}/vocab.json", f"{a.out}/merges.json")
    longest = max(vocab.values(), key=len)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30)  # bytes on macOS
    print(f"trained {len(merges)} merges on {os.path.getsize(a.input) / 1e6:.0f} MB in {secs:.1f}s "
          f"(peak RSS of main process {peak:.2f} GB)")
    print(f"longest token: {longest!r} ({len(longest)} bytes)")
    print("first 10 merges:", merges[:10])
