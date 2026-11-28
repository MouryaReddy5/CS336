"""Draw the samples I reviewed by hand for PII masking and the harmful-content classifiers.

    python scripts/data_spotcheck.py pii      # -> data/cc/pii_sample.jsonl
    python scripts/data_spotcheck.py harmful  # -> data/cc/harmful_sample.jsonl
    python scripts/data_spotcheck.py counts   # PII match counts over all English docs
    python scripts/data_spotcheck.py bullets  # how many Gopher alpha-rule rejections are list bullets

The samples contain real personal data and possibly offensive text, so they stay in the
gitignored data/ folder; only my verdict counts go into data_pipeline/results/.
"""
import json
import random
import sys
from collections import Counter

from data_pipeline.pii import _EMAIL, _IPV4, _PHONE

SRC = "data/cc/warc_scored.jsonl"
PATTERNS = {"email": _EMAIL, "phone": _PHONE, "ip": _IPV4}


def english():
    for l in open(SRC):
        r = json.loads(l)
        if r.get("text") and r["lang_score"] >= 0.5:
            yield r


def pii(per_type=25, seed=0):
    rnd = random.Random(seed)
    found = {k: [] for k in PATTERNS}
    for r in english():
        t = r["text"]
        for k, pat in PATTERNS.items():
            for m in pat.finditer(t):
                found[k].append({"type": k, "url": r["url"], "match": m.group(),
                                 "context": t[max(0, m.start() - 70): m.end() + 70].replace("\n", " ")})
    with open("data/cc/pii_sample.jsonl", "w") as f:
        for k, xs in found.items():
            for x in rnd.sample(xs, min(per_type, len(xs))):
                f.write(json.dumps(x) + "\n")
    print({k: len(v) for k, v in found.items()})


def counts():
    docs = Counter()
    total = Counter()
    n = 0
    for r in english():
        n += 1
        for k, pat in PATTERNS.items():
            c = len(pat.findall(r["text"]))
            total[k] += c
            docs[k] += c > 0
    print(json.dumps({"english_docs": n, "matches": total, "docs_with_match": docs}))


def harmful(k=20, seed=0):
    rs = list(english())
    rnd = random.Random(seed)
    out = []
    for key in ("p_nsfw", "p_toxic"):
        top = sorted(rs, key=lambda r: -r[key])[:k]
        out += [{"group": f"top_{key}", "url": r["url"], key: r[key], "snippet": r["text"][:500]} for r in top]
    low = [r for r in rs if r["p_nsfw"] <= 0.5 and r["p_toxic"] <= 0.5]
    out += [{"group": "random_unflagged", "url": r["url"], "p_nsfw": r["p_nsfw"], "p_toxic": r["p_toxic"],
             "snippet": r["text"][:500]} for r in rnd.sample(low, k)]
    with open("data/cc/harmful_sample.jsonl", "w") as f:
        for x in out:
            f.write(json.dumps(x) + "\n")


def bullets():
    """Resiliparse renders <li> items with a standalone "•", and nav menus are long lists,
    so bullets alone can push a page under Gopher's 80%-alphabetic-words threshold."""
    from data_pipeline.gopher import gopher_failures
    seps = {"•", "|", "-", "–", "·", "»", "›", "/"}
    n = still = 0
    for r in english():
        if "alpha_words" in r["gopher_fails"]:
            n += 1
            t = " ".join(w for w in r["text"].split() if w not in seps)
            still += "alpha_words" in gopher_failures(t)
    res = {"english_docs_failing_alpha_rule": n, "still_failing_without_standalone_bullets_or_separators": still}
    json.dump(res, open("data_pipeline/results/gopher_bullets.json", "w"), indent=2)
    print(res)


if __name__ == "__main__":
    {"pii": pii, "harmful": harmful, "counts": counts, "bullets": bullets}[sys.argv[1]]()
