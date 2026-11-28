"""Run the IsoFLOP sweep: for each compute budget C and each model shape, train on
D = C / (6 N) tokens. Runs execute one after another, each in its own subprocess (a crash
or out-of-memory in one run doesn't take down the sweep), and finished runs are skipped,
so the command can simply be re-run after an interruption.

    python -m scaling.sweep --group iso --budgets 3e13 1e14 3e14
    python -m scaling.sweep --group iso --budgets 1e14 --shapes 320x5   # add one point

Learning rate: unless --extra sets --lr, each run uses lr = min(1e-2, 1.024 / d_model),
i.e. 8e-3 at d_model 128 and 3.2e-3 at d_model 320. This width rule (Adam's best hidden-
layer learning rate falls roughly as 1/width, the muP observation) was chosen from an
8-run probe at C = 1e14 (see the README): one fixed rate favoured whichever end of the
size range it suited, which would bias N_opt.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from scaling.shapes import shape_by_name


def width_lr(d_model: int) -> float:
    return min(1e-2, 1.024 / d_model)

# Shapes trained at each budget. The grid was extended adaptively: the first 3e13
# profile (64x2 ... 256x4) had its minimum at its smallest model, so smaller shapes were
# added and the later budgets were centred lower. Every run that was trained is listed.
PLAN: dict[float, list[str]] = {
    1e13: ["32x2", "48x2", "64x2", "96x2", "128x3", "160x3"],
    3e13: ["32x2", "48x2", "64x2", "96x2", "128x3", "160x3", "192x4", "256x4"],
    1e14: ["48x2", "64x2", "96x2", "128x3", "160x3", "192x4", "256x4", "320x5"],
    3e14: ["64x2", "96x2", "128x3", "160x3", "192x4", "256x4"],
}


def run_name(budget: float, shape: str) -> str:
    return f"C{budget:.0e}_{shape}".replace("+", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="iso", help="subdirectory of runs/scaling")
    ap.add_argument("--budgets", nargs="+", type=float, required=True)
    ap.add_argument("--shapes", nargs="*", default=None, help="override PLAN's shapes")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="passed through to train_run")
    a = ap.parse_args()

    for budget in a.budgets:
        for shape in a.shapes or PLAN[budget]:
            out = f"runs/scaling/{a.group}/{run_name(budget, shape)}"
            if os.path.exists(f"{out}/result.json"):
                print(f"skip {out} (done)", flush=True)
                continue
            n = shape_by_name(shape).n
            tokens = budget / (6 * n)
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "-m", "scaling.train_run", "--shape", shape, "--tokens", f"{tokens:.6g}",
                   "--out", out, *a.extra]
            if "--lr" not in a.extra:
                cmd += ["--lr", f"{width_lr(shape_by_name(shape).d_model):.4g}"]
            if shape_by_name(shape).d_model >= 320:
                # same batch, split in two micro-batches to keep peak GPU memory under ~5 GB
                cmd += ["--grad-accum", "2"]
            print(f"[{time.strftime('%H:%M:%S')}] start {out}: N={n / 1e6:.2f}M D={tokens / 1e6:.2f}M", flush=True)
            with open(f"{out}/stdout.log", "a") as f:
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
            print(f"[{time.strftime('%H:%M:%S')}] end {out}: exit {rc}", flush=True)


if __name__ == "__main__":
    main()
