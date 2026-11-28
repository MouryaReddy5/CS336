"""Turn systems/results/*.json into the README's tables (systems/results/tables.md) and plots
(docs/systems_*.png). Run after the benchmark scripts.

Usage: python scripts/systems_report.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "systems" / "results"
DOCS = ROOT / "docs"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots in fixed order (one colour per implementation, never reused for another).
COLORS = {"naive": "#2a78d6", "naive_compiled": "#eb6834", "sdpa": "#1baf7a", "metal_fa2": "#6250d6",
          "torch_fa2": "#e87ba4"}
LABELS = {"naive": "naive", "naive_compiled": "naive + torch.compile", "sdpa": "F.sdpa (PyTorch MPS)",
          "metal_fa2": "FA2 Metal kernel (ours)", "torch_fa2": "FA2 PyTorch tiles (ours)"}
WS_COLORS = {2: "#2a78d6", 4: "#eb6834", 6: "#1baf7a"}


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, nd=1):
    return "" if x is None else f"{x:.{nd}f}"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def model_tables(out):
    t = load("model_timing.json")
    if t:
        out.append("### Model timing (batch 4, context 512)\n")
        out.append("| size | params | dtype | what fit | forward ms | backward ms | AdamW ms | total ms |")
        out.append("|---|---|---|---|---|---|---|---|")
        for r in t["results"]:
            if "error" in r:
                out.append(f"| {r['size']} | | {r['dtype']} | {r['mode']}: OOM | | | | |")
                continue
            s = r["summary"]
            g = lambda k: f"{s[k]['mean_ms']:.1f} ± {s[k]['std_ms']:.1f}" if k in s else ""
            opt = g("optimizer") if r["mode"] == "train" else ""
            bwd = g("backward") if r["mode"] != "inference" else ""
            out.append(f"| {r['size']} | {r['params'] / 1e6:.0f}M | {r['dtype']} | {r['mode']} | {g('forward')} "
                       f"| {bwd} | {opt} | {g('total') if 'total' in s else ''} |")
        out.append("")
    w = load("model_warmup.json")
    if w:
        out.append("### Per-step time with no warm-up (small, batch 4, context 512), ms\n")
        out.append("| dtype | step 1 | step 2 | step 3 | step 4 | step 5 | mean of steps 6-15 |")
        out.append("|---|---|---|---|---|---|---|")
        for r in w["results"]:
            if "error" in r:
                continue
            st = [x["total"] for x in r["per_step_ms"]]
            rest = st[5:]
            out.append(f"| {r['dtype']} | " + " | ".join(f"{x:.0f}" for x in st[:5]) +
                       f" | {sum(rest) / len(rest):.0f} |")
        out.append("")
    m = load("model_memory.json")
    if m:
        out.append("### Memory (GiB) by context length, batch 4\n")
        out.append("| size | context | dtype | inference: pool after forward | train: live after forward "
                   "| train: pool (peak bound) after step |")
        out.append("|---|---|---|---|---|---|")
        cell = defaultdict(dict)
        for r in m["results"]:
            key = (r["size"], r["context"], r["dtype"])
            if "error" in r:
                cell[key][r["mode"]] = "OOM"
            elif r["mode"] == "inference":
                cell[key]["inference"] = fmt(r["memory"]["after_forward"]["driver_gib"], 2)
            else:
                cell[key]["live"] = fmt(r["memory"]["after_forward"]["allocated_gib"], 2)
                cell[key]["train"] = fmt(r["memory"]["end"]["driver_gib"], 2)
        for (size, ctx, dt), c in cell.items():
            out.append(f"| {size} | {ctx} | {dt} | {c.get('inference', '')} | {c.get('live', '')} | "
                       f"{c.get('train', '')} |")
        out.append("")


def profile_table(out):
    p = load("profile_forward.json")
    if not p:
        return
    out.append("### Forward-pass breakdown of one block (small, batch 4, context 512, fp32)\n")
    out.append(f"torch.profiler (CPU activity): {p['profiler']['profiler_self_cpu_ms']:.1f} ms of self CPU time "
               f"for a forward+backward that took {p['profiler']['wall_ms']:.1f} ms of wall time.\n")
    out.append("| piece | ms | GFLOP | TFLOP/s |")
    out.append("|---|---|---|---|")
    for r in p["breakdown"]:
        out.append(f"| {r['piece']} | {r['ms']:.2f} | {r['gflop']:.2f} | {fmt(r['tflops_per_s'], 2)} |")
    out.append("")


def mixed_table(out):
    m = load("mixed_precision.json")
    if not m:
        return
    out.append("### Accumulating 0.01 one thousand times\n")
    out.append("| case | result | 1000 x (0.01 rounded to the addend dtype) |")
    out.append("|---|---|---|")
    for r in m["accumulation"]:
        out.append(f"| {r['case']} | {r['result']:.6f} | {r['1000 x rounded addend']:.6f} |")
    out.append("")
    out.append("### dtypes under torch.autocast on MPS (handout ToyModel)\n")
    ds = m["autocast_dtypes"]
    keys = list(next(iter(ds.values())).keys())
    out.append("| tensor | " + " | ".join(f"autocast {d.replace('torch.', '')}" for d in ds) + " |")
    out.append("|---|" + "---|" * len(ds))
    for k in keys:
        out.append(f"| {k} | " + " | ".join(ds[d][k].replace("torch.", "") for d in ds) + " |")
    out.append("")


def attention_naive(out):
    a = load("attention_naive.json")
    if not a:
        return
    out.append("### Naive attention, batch 8, non-causal, fp32\n")
    out.append("| impl | d | N | forward ms | backward ms | memory saved for backward (MiB) |")
    out.append("|---|---|---|---|---|---|")
    for r in a["results"]:
        if "error" in r:
            out.append(f"| {LABELS[r['impl']]} | {r['d']} | {r['n']} | {r['error']} | | |")
        else:
            out.append(f"| {LABELS[r['impl']]} | {r['d']} | {r['n']} | {r['forward_ms']:.2f} | "
                       f"{r['backward_ms']:.2f} | {r['memory_for_backward_mib']:.0f} |")
    out.append("")


def attention_flash(out):
    a = load("attention_flash.json")
    if not a:
        return
    rows = a["results"]
    impls = [i for i in COLORS if any(r["impl"] == i for r in rows)]
    for d in (16, 32, 64, 128):
        out.append(f"### Causal attention, batch 1, d = {d}, fp32: forward / backward / forward+backward ms\n")
        out.append("| N | " + " | ".join(LABELS[i] for i in impls) + " |")
        out.append("|---|" + "---|" * len(impls))
        ns = sorted({r["n"] for r in rows if r["d"] == d})
        for n in ns:
            cells = []
            for i in impls:
                r = next((r for r in rows if r["impl"] == i and r["d"] == d and r["n"] == n), None)
                if r is None:
                    cells.append("")
                elif "error" in r:
                    cells.append("OOM" if "memory" in r["error"] else r["error"][:40])
                else:
                    cells.append(f"{r['forward_ms']:.2f} / {r['backward_ms']:.2f} / {r['fwd_bwd_ms']:.2f}")
            out.append(f"| {n} | " + " | ".join(cells) + " |")
        out.append("")
    out.append("### Memory kept for backward (output + saved tensors), causal, batch 1, d = 64, MiB\n")
    out.append("| N | " + " | ".join(LABELS[i] for i in impls) + " |")
    out.append("|---|" + "---|" * len(impls))
    for n in sorted({r["n"] for r in rows if r["d"] == 64}):
        cells = []
        for i in impls:
            r = next((r for r in rows if r["impl"] == i and r["d"] == 64 and r["n"] == n), None)
            cells.append("" if r is None else ("OOM" if "error" in r else f"{r['memory_for_backward_mib']:.1f}"))
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    out.append("")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i in impls:
        rs = [r for r in rows if r["impl"] == i and r["d"] == 64 and "error" not in r]
        axes[0].plot([r["n"] for r in rs], [r["fwd_bwd_ms"] for r in rs], color=COLORS[i], lw=2, marker="o",
                     ms=5, label=LABELS[i])
        axes[1].plot([r["n"] for r in rs], [max(r["memory_for_backward_mib"], 1e-2) for r in rs], color=COLORS[i],
                     lw=2, marker="o", ms=5, label=LABELS[i])
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
    style(axes[0], "Forward + backward time (causal, d = 64)", "sequence length N", "ms")
    style(axes[1], "Memory kept for backward", "sequence length N", "MiB")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "systems_flash_attention.png", dpi=150)
    plt.close(fig)


def allreduce(out):
    a = load("allreduce.json")
    if not a:
        return
    out.append("### gloo all-reduce on one machine (CPU), float32\n")
    out.append("| world size | 1 MB | 10 MB | 100 MB | 1000 MB |")
    out.append("|---|---|---|---|---|")
    by = defaultdict(dict)
    for r in a["results"]:
        by[r["world_size"]][r["size_mb"]] = r
    for ws, d in by.items():
        out.append(f"| {ws} | " + " | ".join(
            f"{d[m]['mean_ms']:.1f} ms ({d[m]['bus_bandwidth_gbps']:.1f} GB/s)" for m in sorted(d)) + " |")
    out.append("")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for ws, d in by.items():
        ms = sorted(d)
        ax.plot(ms, [d[m]["mean_ms"] for m in ms], color=WS_COLORS.get(ws, "k"), lw=2, marker="o", ms=5,
                label=f"{ws} processes")
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, "gloo all-reduce latency (CPU, one machine)", "tensor size (MB)", "ms")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(DOCS / "systems_allreduce.png", dpi=150)
    plt.close(fig)


def ddp(out):
    for f in sorted(RES.glob("ddp_ws*.json")):
        a = json.loads(f.read_text())
        c = a["config"]
        out.append(f"### DDP on CPU/gloo: {c['size']} model, {c['world_size']} ranks, {c['batch']} x "
                   f"{c['context']} tokens per rank, mean of {c['steps']} steps (ms)\n")
        out.append("| variant | step | forward+backward | blocking sync | optimizer | sync / step | "
                   "optimizer state per rank (GiB) | peak RSS per rank (GiB) |")
        out.append("|---|---|---|---|---|---|---|---|")
        for r in a["results"]:
            s = r["summary"]
            g = lambda k: f"{s[k]['mean_ms']:.0f} ± {s[k]['std_ms']:.0f}"
            mem = r["memory"]
            out.append(f"| {r['variant']} | {g('total')} | {g('compute')} | {g('sync')} | {g('optimizer')} | "
                       f"{100 * s['sync']['mean_ms'] / s['total']['mean_ms']:.0f}% | "
                       f"{max(m['optimizer_state_gib'] for m in mem):.3f} | {max(m['peak_rss_gib'] for m in mem):.2f} |")
        out.append("")
        fig, ax = plt.subplots(figsize=(8, 4))
        names = [r["variant"] for r in a["results"]]
        bottom = [0.0] * len(names)
        for k, col, lab in (("compute", "#2a78d6", "forward + backward"), ("sync", "#eb6834", "blocking sync"),
                            ("optimizer", "#1baf7a", "optimizer step")):
            vals = [r["summary"][k]["mean_ms"] / 1e3 for r in a["results"]]
            ax.barh(names, vals, left=bottom, color=col, label=lab, height=0.6, edgecolor="white", linewidth=2)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.invert_yaxis()
        style(ax, f"Time per training step, {c['world_size']} ranks (gloo, CPU)", "seconds", "")
        ax.set_axisbelow(True)
        ax.grid(False, axis="y")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(DOCS / f"systems_ddp_ws{c['world_size']}.png", dpi=150)
        plt.close(fig)


def main():
    DOCS.mkdir(exist_ok=True)
    out = ["# Generated by scripts/systems_report.py from systems/results/*.json\n"]
    for fn in (model_tables, profile_table, mixed_table, attention_naive, attention_flash, allreduce, ddp):
        fn(out)
    (RES / "tables.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
