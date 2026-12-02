#!/usr/bin/env bash
# Called by the existing fixed run entry; does not launch jobs by itself.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
[[ "$(uname -s)" == Linux ]] || { echo 'Use --stage validate on the Mac; model runs require a remote Linux GPU.' >&2; exit 2; }
CONFIG_PATH="${CONFIG_PATH:-$ROOT_DIR/configs/experiment.json}"
SYS_PY="$(command -v python3)"
MODEL_KIND="$("$SYS_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$CONFIG_PATH")"
STORAGE_BASE="${STORAGE_BASE:-$HOME/loop-spec-storage}"
MODEL_DIR="${MODEL_DIR:-$STORAGE_BASE/models}"
OUT_DIR="${OUT_DIR:-$STORAGE_BASE/runs/${ORX_RUN_ID:-manual-$(date +%Y%m%d-%H%M%S)}}"
SPEC_ENV_DIR="${SPEC_ENV_DIR:-$ROOT_DIR/.venv-spec-$MODEL_KIND}"
XLLM_LOOP_DIR="${XLLM_LOOP_DIR:-$ROOT_DIR/.deps/xllm-loop}"
mkdir -p "$OUT_DIR"
printf '::orx:: {"phase":"setup","step":0,"of":1}\n'
CONFIG_PATH="$CONFIG_PATH" SPEC_ENV_DIR="$SPEC_ENV_DIR" XLLM_LOOP_DIR="$XLLM_LOOP_DIR" bash scripts/setup_loop_spec_env.sh
PYTHON_BIN="$SPEC_ENV_DIR/bin/python"
cp "$SPEC_ENV_DIR/resolved-requirements.txt" "$OUT_DIR/resolved-requirements.txt"
printf '::orx:: {"phase":"setup","step":1,"of":1}\n'
# Downloads are an explicit separate preparation step, so launching cannot silently
# replace shared model weights. CLI fails on a missing model directory.
PYTHONUNBUFFERED=1 "$PYTHON_BIN" -m loop_spec.cli --config "$CONFIG_PATH" \
  --model-dir "$MODEL_DIR" --xllm-loop-dir "$XLLM_LOOP_DIR" --out-dir "$OUT_DIR"
