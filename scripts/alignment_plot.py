"""Plot SFT and GRPO training curves from the runs' log.jsonl files.

    python scripts/alignment_plot.py sft  docs/alignment_sft.png  runs/alignment_sft_128 runs/alignment_sft_512 ...
    python scripts/alignment_plot.py grpo docs/alignment_grpo.png runs/alignment_grpo [runs/alignment_grpo_other ...]

The first run directory's name (after "alignment_") is used as its label
unless a label is given as dir=label.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_log(run_dir: Path) -> tuple[list[dict], list[dict]]:
    """(train records, eval records), keeping the last record per step.

    After a resume, steps between the last checkpoint and the crash are
    logged twice; the later (resumed) record is the one that counts.
    """
    train, evals = {}, {}
    for line in (run_dir / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        (evals if r.get("eval") else train)[r["step"]] = r
    return [train[k] for k in sorted(train)], [evals[k] for k in sorted(evals)]


def parse_runs(args: list[str]) -> list[tuple[Path, str]]:
    out = []
    for a in args:
        path, _, label = a.partition("=")
        out.append((Path(path), label or Path(path).name.removeprefix("alignment_")))
    return out


def smooth(xs: list[float], k: int = 5) -> list[float]:
    out = []
    for i in range(len(xs)):
        window = [x for x in xs[max(0, i - k + 1) : i + 1] if x is not None]
        out.append(sum(window) / len(window) if window else None)
    return out


def plot_sft(out: str, runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for path, label in runs:
        train, evals = read_log(path)
        axes[0].plot([r["step"] for r in evals], [r["val_accuracy"] for r in evals], marker="o", label=label)
        axes[1].plot([r["step"] for r in train], smooth([r["train_loss"] for r in train]), label=label)
    axes[0].set(xlabel="optimizer step (32 examples each)", ylabel="validation accuracy (greedy)",
                title="SFT: validation accuracy")
    axes[1].set(xlabel="optimizer step", ylabel="NLL per response token (5-step mean)", title="SFT: training loss")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def plot_grpo(out: str, runs):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    ax = axes.flatten()
    for path, label in runs:
        train, evals = read_log(path)
        steps = [r["step"] for r in train]
        ax[0].plot(steps, smooth([r["reward"] for r in train]), label=f"{label}: train reward")
        ax[0].plot([r["step"] for r in evals], [r["val_accuracy"] for r in evals], marker="o", ls="--",
                   label=f"{label}: val accuracy")
        ax[1].plot(steps, smooth([r["format_reward"] for r in train]), label=f"{label}: train")
        ax[1].plot([r["step"] for r in evals], [r["val_format_rate"] for r in evals], marker="o", ls="--",
                   label=f"{label}: val")
        ax[2].plot(steps, smooth([r["response_tokens"] for r in train]), label=label)
        ax[3].plot(steps, smooth([r["entropy"] for r in train]), label=label)
        if train and train[0].get("clip_fraction") is not None:
            ax[4].plot(steps, smooth([r["clip_fraction"] for r in train]), label=label)
        ax[5].plot(steps, smooth([r["frac_groups_with_signal"] for r in train]), label=label)
    titles = [
        ("reward / accuracy", "train reward (5-step mean); val accuracy"),
        ("format", "fraction well formatted"),
        ("response length", "tokens per rollout (5-step mean)"),
        ("entropy", "mean token entropy (nats)"),
        ("clip fraction", "fraction of response tokens clipped"),
        ("groups with signal", "fraction of groups with reward spread"),
    ]
    for a, (t, y) in zip(ax, titles):
        a.set(title=f"GRPO: {t}", xlabel="GRPO step", ylabel=y)
        a.grid(alpha=0.3)
        if a.lines:
            a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    kind, out, *dirs = sys.argv[1:]
    {"sft": plot_sft, "grpo": plot_grpo}[kind](out, parse_runs(dirs))
    print("wrote", out)
