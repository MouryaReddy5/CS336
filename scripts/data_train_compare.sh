#!/usr/bin/env bash
# Filtered vs. unfiltered training comparison (A4 section 10). Two identical models
# (scaling/train_run.py, same shape, seed, schedule, token budget); only the training
# text differs. Both are evaluated on the same held-out *filtered* text.
#   nohup scripts/data_train_compare.sh > runs/data_lm/compare.log 2>&1 &
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=.
mkdir -p runs/data_lm
TOKENS=${TOKENS:-2e7}
LR=${LR:-4e-3}
for corpus in filtered unfiltered; do
  .venv/bin/python -m scaling.train_run --shape 256x4 --tokens "$TOKENS" --lr "$LR" \
    --train "data/lm/${corpus}_train.npy" --val data/lm/filtered_valid.npy \
    --out "runs/data_lm/${corpus}"
done
