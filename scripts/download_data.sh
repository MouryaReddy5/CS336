#!/usr/bin/env bash
# Download TinyStories (Eldan & Li, 2023), GPT-4 generated version, from Hugging Face.
# Usage: scripts/download_data.sh [train_megabytes]
#   train_megabytes: only fetch the first N MB of the 2.2 GB training file (default: all).
set -euo pipefail
mkdir -p data
BASE=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main
curl -L --fail -o data/TinyStoriesV2-GPT4-valid.txt "$BASE/TinyStoriesV2-GPT4-valid.txt"
if [ "${1:-}" != "" ]; then
  # Partial download, then cut back to the last complete story so no document is truncated.
  curl -L --fail -r 0-$(( $1 * 1024 * 1024 - 1 )) -o data/train.partial "$BASE/TinyStoriesV2-GPT4-train.txt"
  python3 - <<'PY'
data = open("data/train.partial", "rb").read()
end = data.rfind(b"<|endoftext|>") + len(b"<|endoftext|>")
open("data/TinyStoriesV2-GPT4-train.txt", "wb").write(data[:end] + b"\n")
PY
  rm data/train.partial
else
  curl -L --fail -o data/TinyStoriesV2-GPT4-train.txt "$BASE/TinyStoriesV2-GPT4-train.txt"
fi
ls -lh data
