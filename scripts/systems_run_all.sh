#!/usr/bin/env bash
# Re-run every Assignment 2 benchmark and regenerate the tables and plots.
# Takes roughly an hour on an M5 MacBook. Run on an otherwise idle machine: timings are
# meaningless if another job is using the GPU or the CPU cores.
set -euo pipefail
# The GPU scripts cap the MPS allocator so an oversized model fails with an out-of-memory error
# instead of swapping. The published results used 0.6 (= 10.66 GiB on this 24 GB machine)
# because other jobs shared the GPU; on an idle machine the default of 1.0 lets more fit.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.6}
export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.5}
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY scripts/systems_mixed_precision.py
$PY scripts/systems_profile.py
$PY scripts/systems_benchmark_model.py warmup
$PY scripts/systems_benchmark_model.py timing
$PY scripts/systems_benchmark_model.py memory --sizes small
$PY scripts/systems_benchmark_attention.py naive
$PY scripts/systems_benchmark_attention.py flash
$PY scripts/systems_benchmark_allreduce.py
$PY scripts/systems_benchmark_ddp.py --world-size 2
$PY scripts/systems_benchmark_ddp.py --world-size 4
$PY scripts/systems_report.py
