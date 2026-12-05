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
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTHONUNBUFFERED=1
printf '[spec-run] commit=%s host=%s model_dir=%s out_dir=%s\n' "${ORX_COMMIT:-manual}" "$(hostname)" "$MODEL_DIR" "$OUT_DIR"
"$SYS_PY" -c 'import json,sys; print("[spec-run] config="+json.dumps(json.load(open(sys.argv[1])),sort_keys=True))' "$CONFIG_PATH"
# Check before dependency installation; the model entry holds the lock across GPU execution.
"$SYS_PY" - "$CONFIG_PATH" <<'PYGUARD'
import json, sys
from loop_spec.preflight import reserve_gpu
cfg = json.load(open(sys.argv[1]))
if int(cfg.get("gpu_wait_for_sibling_sec", 0)) > 0:
    # Fast non-blocking sanity check: at least one GPU must be idle OR held by our own sibling lock
    from loop_research.gpu_utils import GPULock, query_gpus
    gpus = query_gpus()
    min_vram = cfg.get("min_vram_mib", 0)
    ok = False
    for g in gpus:
        if g.mem_total_mib < min_vram:
            continue
        if g.is_idle:
            ok = True
            break
        lk = GPULock(g.index)
        if lk.try_acquire():
            lk.release()
        else:
            ok = True
            break
    if not ok:
        raise RuntimeError("All eligible GPUs are occupied by other users; stopping without waiting.")
    print(f'[spec-run] GPU preflight passed ({len(gpus)} GPUs detected; exclusive lock acquired at CLI start)', flush=True)
else:
    with reserve_gpu(cfg) as gpu:
        print('[spec-run] idle GPU preflight: '+json.dumps(gpu),flush=True)
PYGUARD
printf '::orx:: {"phase":"setup","step":0,"of":1}\n'
CONFIG_PATH="$CONFIG_PATH" SPEC_ENV_DIR="$SPEC_ENV_DIR" XLLM_LOOP_DIR="$XLLM_LOOP_DIR" bash scripts/setup_loop_spec_env.sh
if [[ -f "$SPEC_ENV_DIR/python_bin.txt" ]]; then
  PYTHON_BIN="$(cat "$SPEC_ENV_DIR/python_bin.txt")"
else
  PYTHON_BIN="$SPEC_ENV_DIR/bin/python"
fi
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
if [[ -f "$SPEC_ENV_DIR/toolchain.env" ]]; then
  source "$SPEC_ENV_DIR/toolchain.env"
fi
if [[ -f "$SPEC_ENV_DIR/resolved-requirements.txt" ]]; then
  cp "$SPEC_ENV_DIR/resolved-requirements.txt" "$OUT_DIR/resolved-requirements.txt"
fi
printf '::orx:: {"phase":"setup","step":1,"of":1}\n'
# Downloads are an explicit separate preparation step, so launching cannot silently
# replace shared model weights. CLI fails on a missing model directory.
PYTHONUNBUFFERED=1 "$PYTHON_BIN" -m loop_spec.cli --config "$CONFIG_PATH" \
  --model-dir "$MODEL_DIR" --xllm-loop-dir "$XLLM_LOOP_DIR" --out-dir "$OUT_DIR"
