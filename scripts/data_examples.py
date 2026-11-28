"""Print a few random documents removed at each stage, and a few that were kept, for the
README's qualitative examples (which describe them rather than quote them).

    python scripts/data_examples.py warc > data/cc/examples_warc.txt
"""
import json
import random
import sys

from data_pipeline.pipeline import Thresholds, stage1_reason

name = sys.argv[1]
th = Thresholds()
rnd = random.Random(0)
recs = [json.loads(l) for l in open(f"data/cc/{name}_scored.jsonl")]
kept_urls = {json.loads(l)["url"] for l in open(f"data/cc/{name}_filtered.jsonl")}
by = {}
for r in recs:
    why = stage1_reason(r, th)
    if why is None:
        why = "kept" if r["url"] in kept_urls else "stage2 (line dedup / quality / minhash)"
    by.setdefault(why, []).append(r)
for why, rs in by.items():
    print(f"===== {why}: {len(rs)} docs")
    for r in rnd.sample(rs, min(3, len(rs))):
        text = " ".join(r.get("text", "").split())[:400] or "(non-English text not stored)"
        print(f"--- {r['url']}  lang={r['lang']}:{r['lang_score']:.2f} gopher={r.get('gopher_fails')} "
              f"p_quality_raw={r.get('p_quality')}")
        print(text)
