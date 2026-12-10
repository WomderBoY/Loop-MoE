#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ "$(uname -s)" == Linux ]] || { echo 'Run model comparisons on the remote Linux server.' >&2; exit 2; }
source scripts/a800_compare_env.sh
export PYTHONUNBUFFERED=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export OUT_DIR="$LOOP_COMPARE_ROOT/runs/${ORX_RUN_ID:-manual-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT_DIR"
# The migrated environments are separate, immutable dependency snapshots.
# The stdlib launcher reserves a fully idle physical GPU before importing CUDA.
exec python3 -m loop_spec.comparison.launch --config configs/experiment.json --out-dir "$OUT_DIR"
