"""Train the fastText quality classifier: Wikipedia text (positive) vs. random English
Common Crawl text (negative).

    python scripts/data_train_quality.py --wiki data/wiki/enwiki-*.parquet \
        --cc data/cc/wet_extra/extra_1.warc.wet.gz --n 8000

The assignment's positives are pages *linked from* Wikipedia; fetching those means crawling
tens of thousands of third-party URLs, so this uses Wikipedia articles themselves as a
proxy (from the wikimedia/wikipedia dump on Hugging Face, one 156k-article shard).
Negatives come from a WET file of a *different* crawl segment than the WARC the pipeline
filters, so the classifier is never scored on documents it was trained on.

Both sides get the same preprocessing (whitespace collapsed, truncated to the first 500
words) so that document length and line structure can't be used as shortcuts. The
held-out split is 10%.
"""
import argparse
import json
import os
import random
import fasttext
import pyarrow.parquet as pq

from data_pipeline import classifiers
from data_pipeline.classifiers import quality_prep as prep
from data_pipeline.extract import iter_wet


ap = argparse.ArgumentParser()
ap.add_argument("--wiki", required=True)
ap.add_argument("--cc", required=True)
ap.add_argument("--n", type=int, default=8000, help="examples per class")
ap.add_argument("--out", default="data/classifiers/quality.bin")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rnd = random.Random(a.seed)

wiki = [t for t in pq.read_table(a.wiki, columns=["text"]).column("text").to_pylist() if len(t.split()) >= 100]
rnd.shuffle(wiki)
cc = []
for _, _, text in iter_wet(a.cc):
    if len(text.split()) < 100:
        continue  # same minimum length as the positives
    lang, score = classifiers.identify_language(text)
    if lang == "en" and score >= 0.5:
        cc.append(text)
rnd.shuffle(cc)
n = min(a.n, len(wiki), len(cc))
examples = [("wiki", prep(t)) for t in wiki[:n]] + [("cc", prep(t)) for t in cc[:n]]
rnd.shuffle(examples)
split = int(0.9 * len(examples))
os.makedirs("data/quality", exist_ok=True)
for name, rows in (("train", examples[:split]), ("valid", examples[split:])):
    with open(f"data/quality/{name}.txt", "w") as f:
        for label, text in rows:
            f.write(f"__label__{label} {text}\n")

model = fasttext.train_supervised("data/quality/train.txt", epoch=5, lr=0.5, wordNgrams=2, dim=64, seed=a.seed,
                                  thread=4, verbose=0)
model.save_model(a.out)

valid = examples[split:]
tp = fp = fn = tn = 0
for label, text in valid:
    pred = classifiers.predict(model, text)[0][0]  # text is already prepped
    tp += pred == "wiki" and label == "wiki"
    fp += pred == "wiki" and label == "cc"
    fn += pred == "cc" and label == "wiki"
    tn += pred == "cc" and label == "cc"
res = {"examples_per_class": n, "train": split, "valid": len(valid),
       "valid_accuracy": (tp + tn) / len(valid), "precision_wiki": tp / max(tp + fp, 1), "recall_wiki": tp / max(tp + fn, 1),
       "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
       "hyperparameters": {"epoch": 5, "lr": 0.5, "wordNgrams": 2, "dim": 64, "max_words": 500}}
json.dump(res, open("data_pipeline/results/quality_classifier.json", "w"), indent=2)
print(json.dumps(res, indent=2))
