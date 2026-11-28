"""Build the text files for the filtered-vs-unfiltered training comparison.

    python scripts/data_make_lm_corpora.py

* filtered train   - pipeline output for WET files extra_2..6 (data/cc/wet_filtered.jsonl)
* unfiltered train - the raw WET documents of the same five files, every language, no
                     filtering, in random order, capped at 300 MB
* filtered valid   - pipeline output for the WET file of a different crawl segment
                     (data/cc/wetval_filtered.jsonl), so neither model saw it
* tokenizer mix    - the first 50 MB of each training file, so the shared 10k BPE
                     vocabulary is not tuned to only one side

Documents are separated by <|endoftext|>; any literal occurrence inside a page is removed.
"""
import json
import os
import random

from data_pipeline.extract import iter_wet

EOT = "<|endoftext|>"
OUT = "data/lm"
os.makedirs(OUT, exist_ok=True)
rnd = random.Random(0)


def write(path, docs, cap_bytes=None):
    n = size = 0
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            d = d.replace(EOT, "").strip()
            if not d:
                continue
            b = len(d.encode("utf-8")) + len(EOT)
            if cap_bytes and size + b > cap_bytes:
                break
            f.write(d + EOT)
            size += b
            n += 1
    return {"docs": n, "bytes": size}


stats = {}
filt = [json.loads(l)["text"] for l in open("data/cc/wet_filtered.jsonl")]
rnd.shuffle(filt)
stats["filtered_train"] = write(f"{OUT}/filtered_train.txt", filt)
raw = [t for i in range(2, 7) for _, _, t in iter_wet(f"data/cc/wet_extra/extra_{i}.warc.wet.gz")]
rnd.shuffle(raw)
stats["unfiltered_train"] = write(f"{OUT}/unfiltered_train.txt", raw, cap_bytes=300_000_000)
stats["filtered_valid"] = write(f"{OUT}/filtered_valid.txt", [json.loads(l)["text"] for l in open("data/cc/wetval_filtered.jsonl")])
with open(f"{OUT}/tok_mix.txt", "w", encoding="utf-8") as out:
    for name in ("filtered_train", "unfiltered_train"):
        with open(f"{OUT}/{name}.txt", encoding="utf-8") as f:
            chunk = f.read(50_000_000)
        out.write(chunk[: chunk.rfind(EOT) + len(EOT)])
json.dump(stats, open("data_pipeline/results/lm_corpora.json", "w"), indent=2)
print(stats)
