"""Extract text from every HTML response in the WARC with Resiliparse and compare it with
Common Crawl's own WET extraction of the same records (matched by WARC record id).

    python scripts/data_compare_wet.py data/cc/sample.warc.gz data/cc/sample.warc.wet.gz

Writes data/cc/extracted.jsonl (gitignored) and data_pipeline/results/extraction_vs_wet.json.
"""
import json
import multiprocessing as mp
import re
import statistics
import sys
from collections import Counter

from resiliparse.extract.html2text import extract_plain_text

from data_pipeline.extract import decode_html, iter_warc_html, iter_wet

WS = re.compile(r"\s+")


def extract(item):
    url, rid, payload, charset = item
    html, enc = decode_html(payload, charset)
    return {"url": url, "record_id": rid, "encoding": enc, "declared": charset, "text": extract_plain_text(html)}


def words(t):
    return set(WS.split(t.lower().strip())) - {""}


def main(warc, wet, out_jsonl="data/cc/extracted.jsonl", out_json="data_pipeline/results/extraction_vs_wet.json"):
    items = ((r.url, r.record_id, r.payload, r.charset) for r in iter_warc_html(warc))
    mine = {}
    with mp.get_context("fork").Pool(6) as pool, open(out_jsonl, "w") as f:
        for rec in pool.imap(extract, items, chunksize=32):
            f.write(json.dumps(rec) + "\n")
            mine[rec["record_id"]] = rec
    wet_docs = {rid: (url, text) for url, rid, text in iter_wet(wet)}

    enc = Counter()
    for r in mine.values():
        if r["encoding"] == "utf-8":
            enc["utf-8 (strict decode succeeded)"] += 1
        elif r["declared"] and r["encoding"] == r["declared"].lower():
            enc["declared charset"] += 1
        else:
            enc[f"detected: {r['encoding']}"] += 1

    matched = [(mine[rid]["text"], wet_docs[rid][1]) for rid in mine if rid in wet_docs]
    jacc, ratio, identical = [], [], 0
    for a, b in matched:
        wa, wb = words(a), words(b)
        jacc.append(len(wa & wb) / max(len(wa | wb), 1))
        ratio.append(len(a) / max(len(b), 1))
        identical += WS.sub(" ", a).strip() == WS.sub(" ", b).strip()
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
    res = {
        "html_records": len(mine),
        "wet_records": len(wet_docs),
        "matched": len(matched),
        "encodings": dict(enc.most_common(12)),
        "empty_extractions": sum(not r["text"].strip() for r in mine.values()),
        "identical_after_whitespace_normalization": identical,
        "word_set_jaccard": {"median": statistics.median(jacc), "p10": q(jacc, 0.1), "p90": q(jacc, 0.9),
                             "frac_ge_0.9": sum(j >= 0.9 for j in jacc) / len(jacc),
                             "frac_lt_0.5": sum(j < 0.5 for j in jacc) / len(jacc)},
        "char_length_ratio_mine_over_wet": {"median": statistics.median(ratio), "p10": q(ratio, 0.1),
                                            "p90": q(ratio, 0.9)},
        "total_chars": {"mine": sum(len(a) for a, _ in matched), "wet": sum(len(b) for _, b in matched)},
    }
    json.dump(res, open(out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
