#!/usr/bin/env bash
# Install only; never load a model or start an experiment. Linux server only.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
[[ "$(uname -s)" == Linux ]] || { echo 'GPU environment setup is for the Linux server only.' >&2; exit 2; }
CONFIG_PATH="${CONFIG_PATH:-configs/loop_spec/inkling.json}"
BASE_PYTHON="${BASE_PYTHON:-$(command -v python3)}"
MODEL_KIND="$("$BASE_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$CONFIG_PATH")"
SPEC_ENV_DIR="${SPEC_ENV_DIR:-$ROOT_DIR/.venv-spec-$MODEL_KIND}"
# uv is a standalone installer; using its binary does not share the old venv.
UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" && -x "$HOME/inkling-vllm-env/bin/uv" ]]; then
  UV_BIN="$HOME/inkling-vllm-env/bin/uv"
fi
if [[ ! -x "$SPEC_ENV_DIR/bin/python" ]]; then
  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" venv --python "$BASE_PYTHON" "$SPEC_ENV_DIR"
  else
    "$BASE_PYTHON" -m venv "$SPEC_ENV_DIR"
  fi
fi
SPEC_PYTHON="$SPEC_ENV_DIR/bin/python"
if [[ -n "$UV_BIN" ]]; then
  INSTALL=("$UV_BIN" pip install --python "$SPEC_PYTHON")
else
  INSTALL=("$SPEC_PYTHON" -m pip install)
fi
if [[ "$MODEL_KIND" == inkling ]]; then
  "$SPEC_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3,12), "Inkling dependency lock targets Python 3.12"'
  echo '[spec-setup] Installing Linux/Python3.12 resolved dependency lock (transformers 5.24.1)'
  "${INSTALL[@]}" -r requirements-loop-spec-inkling.lock.txt
  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" pip check --python "$SPEC_PYTHON"
  else
    "$SPEC_PYTHON" -m pip check
  fi
  "$SPEC_PYTHON" -c 'from loop_spec.preflight import inkling_capabilities; print(inkling_capabilities())'
else
  "${INSTALL[@]}" -r requirements-loop-spec-ifm.txt --extra-index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
  XLLM_LOOP_DIR="${XLLM_LOOP_DIR:-$ROOT_DIR/.deps/xllm-loop}"
  XLLM_REV=755c7b3a91081fe0f83500eabd53bd2490b8b745
  if [[ ! -d "$XLLM_LOOP_DIR/.git" ]]; then
    mkdir -p "$(dirname "$XLLM_LOOP_DIR")"
    git clone --no-checkout https://github.com/ifm-ai/xllm-loop.git "$XLLM_LOOP_DIR"
  fi
  if [[ -n "$(git -C "$XLLM_LOOP_DIR" status --porcelain)" ]]; then
    echo 'Refusing to change a dirty xllm dependency checkout.' >&2; exit 2
  fi
  if ! git -C "$XLLM_LOOP_DIR" cat-file -e "$XLLM_REV^{commit}" 2>/dev/null; then
    git -C "$XLLM_LOOP_DIR" fetch --depth=1 origin "$XLLM_REV"
  fi
  git -C "$XLLM_LOOP_DIR" checkout --detach "$XLLM_REV"
fi
if [[ -n "$UV_BIN" ]]; then
  "$UV_BIN" pip freeze --python "$SPEC_PYTHON" > "$SPEC_ENV_DIR/resolved-requirements.txt"
else
  "$SPEC_PYTHON" -m pip freeze > "$SPEC_ENV_DIR/resolved-requirements.txt"
fi
printf 'Environment ready: %s\n' "$SPEC_ENV_DIR"
