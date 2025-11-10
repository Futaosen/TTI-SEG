#!/usr/bin/env bash
set -euo pipefail

# Simple wrapper to run TTI-Seg training with Hydra overrides
# Usage examples:
#   bash scripts/run_experiment.sh paths=server experiment=baseline_pastis trainer.devices=4
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_experiment.sh paths=server trainer.devices=2

source "$HOME/miniconda3/etc/profile.d/conda.sh" || true
if conda env list | grep -E '^tti-seg[[:space:]]' >/dev/null 2>&1; then
  conda activate tti-seg
fi

# Reasonable default thread settings
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

python -u scripts/train.py "$@"

