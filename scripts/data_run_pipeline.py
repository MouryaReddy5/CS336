"""Run the filtering pipeline end to end and write the funnel.

    # stage 1 (slow, parallel): score every document of the WARC sample
    python scripts/data_run_pipeline.py score --warc data/cc/sample.warc.gz --name warc
    # stage 2 + funnel (fast): thresholds, line dedup, MinHash dedup, PII masking
    python scripts/data_run_pipeline.py funnel --name warc

    # the same over WET files (Common Crawl's own text extraction), for the training run
    python scripts/data_run_pipeline.py score --wet data/cc/wet_extra/extra_{2,3,4}.warc.wet.gz --name wet
    python scripts/data_run_pipeline.py funnel --name wet

Scored records go to data/cc/<name>_scored.jsonl, the filtered corpus to
data/cc/<name>_filtered.jsonl (both gitignored); the funnel and stage statistics to
data_pipeline/results/funnel_<name>.json.
"""
import argparse
import itertools
import json
import time
from collections import Counter

from data_pipeline.extract import iter_warc_html, iter_wet
from data_pipeline.pipeline import Thresholds, score_all, stage1_reason, stage2


def cmd_score(a):
    if a.warc:
        items = ((r.url, r.payload, r.charset, True) for r in iter_warc_html(a.warc))
    else:
        items = ((url, text, None, False) for path in a.wet for url, _, text in iter_wet(path))
    t = time.time()
    n = 0
    with open(f"data/cc/{a.name}_scored.jsonl", "w") as f:
        for rec in score_all(items, workers=a.workers):
            f.write(json.dumps(rec) + "\n")
            n += 1
            if n % 2000 == 0:
                print(f"{n} docs, {time.time() - t:.0f}s", flush=True)
    elapsed = time.time() - t
    json.dump({"docs": n, "seconds": elapsed, "workers": a.workers},
              open(f"data_pipeline/results/score_time_{a.name}.json", "w"), indent=2)
    print(f"scored {n} docs in {elapsed:.0f}s with {a.workers} workers")


def cmd_funnel(a):
    th = Thresholds()
    recs = [json.loads(l) for l in open(f"data/cc/{a.name}_scored.jsonl")]
    reasons = [stage1_reason(r, th) for r in recs]
    tok = lambda rs: sum(r.get("tokens", 0) for r in rs)

    funnel = [("input documents", len(recs), tok(recs))]
    order = ["empty", "language", "harmful", "gopher"]
    labels = {"empty": "non-empty text", "language": f"English (fastText P(en) >= {th.lang_score})",
              "harmful": f"not NSFW / toxic (P <= {th.nsfw})", "gopher": "passes Gopher rules"}
    alive = list(zip(recs, reasons))
    for stage in order:
        alive = [(r, why) for r, why in alive if why != stage]
        funnel.append((labels[stage], len(alive), tok([r for r, _ in alive])))
    survivors = [r for r, why in alive]
    assert all(why is None for _, why in alive)

    kept, s2 = stage2(survivors, th)
    funnel.append((f"exact line dedup (docs left with >= {th.min_words_after_line_dedup} words)",
                   s2["docs_after_line_dedup"], s2["tokens_after_line_dedup"]))
    funnel.append((f"quality classifier P(wiki) >= {th.quality:g} (on line-deduped text)",
                   s2["docs_after_quality"], s2["tokens_after_quality"]))
    funnel.append(("MinHash/LSH fuzzy dedup (J >= %.1f), then PII masking" % th.minhash[3], len(kept), sum(d["final_tokens"] for d in kept)))

    # each filter on its own, over English documents (shows how much the filters overlap)
    en = [r for r in recs if r["lang"] == "en" and r["lang_score"] >= th.lang_score]
    alone = {
        "nsfw": sum(r["p_nsfw"] > th.nsfw for r in en),
        "toxic": sum(r["p_toxic"] > th.toxic for r in en),
        "gopher_any": sum(bool(r["gopher_fails"]) for r in en),
        "gopher_full_any": sum(bool(r["gopher_full_fails"]) for r in en),
        "quality_on_raw_text": sum(r["p_quality"] < th.quality for r in en),
    }
    rules = Counter(f for r in en for f in r["gopher_fails"])
    rules_full = Counter(f for r in en for f in r["gopher_full_fails"])
    qs = sorted(r["p_quality"] for r in en)
    res = {
        "thresholds": th.__dict__,
        "funnel": [{"stage": s, "docs": d, "gpt2_tokens": t} for s, d, t in funnel],
        "english_docs": len(en),
        "rejected_by_each_filter_alone_among_english": alone,
        "gopher_rule_counts_among_english": dict(rules),
        "gopher_full_rule_counts_among_english": dict(rules_full),
        "p_quality_raw_text_quantiles_english": {p: round(qs[int(p * (len(qs) - 1))], 4) for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "stage2": s2,
    }
    json.dump(res, open(f"data_pipeline/results/funnel_{a.name}.json", "w"), indent=2)
    with open(f"data/cc/{a.name}_filtered.jsonl", "w") as f:
        for d in kept:
            f.write(json.dumps({"url": d["url"], "text": d["text"]}) + "\n")
    w = max(len(s) for s, _, _ in funnel)
    print(f"{'stage':<{w}}  {'docs':>7}  {'tokens':>11}")
    for s, d, t in funnel:
        print(f"{s:<{w}}  {d:>7}  {t:>11,}")
    print(json.dumps({k: v for k, v in res.items() if k not in ("funnel", "thresholds")}, indent=1))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("score")
p.add_argument("--warc")
p.add_argument("--wet", nargs="*")
p.add_argument("--name", required=True)
p.add_argument("--workers", type=int, default=6)
p = sub.add_parser("funnel")
p.add_argument("--name", required=True)
a = ap.parse_args()
{"score": cmd_score, "funnel": cmd_funnel}[a.cmd](a)
