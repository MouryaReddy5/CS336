"""Plot train/validation loss from a run's log.jsonl.

    python scripts/plot.py runs/base docs/loss.png
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

run, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(f"{run}/log.jsonl")]
tr = [(r["tokens"] / 1e6, r["train_loss"]) for r in rows if "train_loss" in r]
va = [(r["tokens"] / 1e6, r["val_loss"]) for r in rows if "val_loss" in r]
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
ax.plot(*zip(*tr), label="train (single batch)", color="#b4532a", alpha=0.6, lw=1)
ax.plot(*zip(*va), label="validation", color="#2f6fb0", marker="o", ms=3, lw=1.8)
ax.set_xlabel("training tokens (millions)")
ax.set_ylabel("cross-entropy loss (nats/token)")
ax.set_ylim(1, 4.5)
ax.grid(alpha=0.3)
ax.legend()
ax.set_title(f"TinyStories, final validation loss {va[-1][1]:.3f}")
fig.tight_layout()
fig.savefig(out)
print("saved", out)
