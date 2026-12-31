#!/usr/bin/env bash
set -euo pipefail

# Run TimeH2O-v1.5 on the full TIME benchmark using uv (h2ofm needs Python 3.12 or later).
# The weights are gated: accept the license on https://huggingface.co/h2oai/timeh2o-v1.5 and run `hf auth login`.
# Results go to output/results/TimeH2O-v1.5/.

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is required to run this script" >&2
  echo "install it from https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-./output/results/TimeH2O-v1.5}"

# Newer pyarrow versions need NumPy 2, and TIME pins NumPy 1.26.
uv run --python 3.12 --with "h2ofm==0.43.2" --with "pyarrow<22" python experiments/timeh2o_model.py \
  --dataset all_datasets \
  --output-dir "${OUTPUT_DIR}"
