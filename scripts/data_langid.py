"""Language ID over the extracted WARC sample, plus a hand-labeled spot check.

    python scripts/data_langid.py sample    # writes data/cc/langid_sample.jsonl to label by hand
    python scripts/data_langid.py report    # distribution + accuracy against the hand labels

Hand labels live in data_pipeline/results/langid_labels.json: {url: ISO code}. I wrote
them by reading each sampled page's text (first ~600 characters, more where needed).
"""
import json
import random
import sys
from collections import Counter

from data_pipeline.classifiers import identify_language

SRC = "data/cc/extracted.jsonl"
LABELS = "data_pipeline/results/langid_labels.json"


def load():
    for line in open(SRC):
        r = json.loads(line)
        if r["text"].strip():
            yield r


def sample(n=50, seed=0):
    docs = list(load())
    rnd = random.Random(seed)
    with open("data/cc/langid_sample.jsonl", "w") as f:
        for r in rnd.sample(docs, n):
            lang, score = identify_language(r["text"])
            f.write(json.dumps({"url": r["url"], "pred": lang, "score": round(score, 3), "snippet": r["text"][:600]}) + "\n")


def report():
    langs, chars = Counter(), Counter()
    en_scores = []
    for r in load():
        lang, score = identify_language(r["text"])
        langs[lang] += 1
        chars[lang] += len(r["text"])
        if lang == "en":
            en_scores.append(score)
    total = sum(langs.values())
    en_scores.sort()
    res = {
        "docs_with_text": total,
        "english_fraction_docs": langs["en"] / total,
        "english_fraction_chars": chars["en"] / sum(chars.values()),
        "top_languages": {k: round(v / total, 4) for k, v in langs.most_common(12)},
        "english_score_quantiles": {p: round(en_scores[int(p * (len(en_scores) - 1))], 3) for p in (0.05, 0.1, 0.25, 0.5)},
        "english_docs_with_score_below": {t: sum(s < t for s in en_scores) for t in (0.5, 0.65, 0.8)},
    }
    labels = json.load(open(LABELS))
    samp = [json.loads(l) for l in open("data/cc/langid_sample.jsonl")]
    rows = [(s["pred"], labels[s["url"]], s["score"]) for s in samp if s["url"] in labels]
    res["hand_labeled"] = len(rows)
    res["hand_label_accuracy"] = sum(p == t for p, t, _ in rows) / len(rows)
    res["hand_label_errors"] = [{"pred": p, "true": t, "score": sc} for p, t, sc in rows if p != t]
    # English as a binary decision at the pipeline threshold
    for th in (0.5, 0.65):
        tp = sum(p == "en" and sc >= th and t == "en" for p, t, sc in rows)
        fp = sum(p == "en" and sc >= th and t != "en" for p, t, sc in rows)
        fn = sum(t == "en" and not (p == "en" and sc >= th) for p, t, sc in rows)
        res[f"english_at_{th}"] = {"tp": tp, "fp": fp, "fn": fn}
    json.dump(res, open("data_pipeline/results/langid.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    {"sample": sample, "report": report}[sys.argv[1]]()
