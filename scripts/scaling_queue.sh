#!/usr/bin/env bash
# The GPU queue for the scaling study, in the order it was run. Every step skips runs
# that already have result.json, so re-running this script resumes where it stopped.
#   nohup scripts/scaling_queue.sh > runs/scaling/queue.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=.
# 1. learning-rate probe at C = 1e14 on a small and a large shape (fixed rates)
for lr in 1e-3 2e-3 4e-3 8e-3; do
  $PY -m scaling.sweep --group lr$lr --budgets 1e14 --shapes 128x3 320x5 --extra --lr $lr
done
# 2. the IsoFLOP grid with the width-scaled learning rate (C1e14_128x3 is identical to
#    lr8e-3/C1e14_128x3, whose result was copied in rather than re-run)
$PY -m scaling.sweep --group iso --budgets 3e13  # first pass: 64x2 ... 256x4
# 3. after the first 3e13 profile bottomed out at its smallest model: smaller shapes, a
#    1e13 budget, and the 1e14 runs, smallest first (PLAN in scaling/sweep.py)
$PY -m scaling.sweep --group iso --budgets 3e13 1e13 1e14
# (the Mac was paused here; the queue was resumed with `nice -n 10`, C1e14_48x2 from its checkpoint)
