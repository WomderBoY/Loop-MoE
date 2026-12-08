#!/usr/bin/env bash
# Install only; never load a model or start an experiment. Linux server only.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
[[ "$(uname -s)" == Linux ]] || { echo 'GPU environment setup is for the Linux server only.' >&2; exit 2; }
CONFIG_PATH="${CONFIG_PATH:-configs/loop_spec/inkling.json}"
BASE_PYTHON="${BASE_PYTHON:-$(command -v python3)}"
MODEL_KIND="$("$BASE_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$CONFIG_PATH")"
STAGE="$("$BASE_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage"])' "$CONFIG_PATH")"
SPEC_ENV_DIR="${SPEC_ENV_DIR:-$ROOT_DIR/.venv-spec-$MODEL_KIND}"
if [[ "$STAGE" == phase2_p1_oracle ]]; then
  for SPEC_PYTHON in "$HOME/loop-moe-env/bin/python" "$SPEC_ENV_DIR/bin/python" "$BASE_PYTHON"; do
    if [[ -x "$SPEC_PYTHON" ]] && "$SPEC_PYTHON" -c 'import torch, numpy' >/dev/null 2>&1; then
      mkdir -p "$SPEC_ENV_DIR"
      printf '%s\n' "$SPEC_PYTHON" > "$SPEC_ENV_DIR/python_bin.txt"
      "$SPEC_PYTHON" -m pip freeze > "$SPEC_ENV_DIR/resolved-requirements.txt" 2>/dev/null || true
      printf '[spec-setup] CPU analysis environment: %s\n' "$SPEC_PYTHON"
      exit 0
    fi
  done
  "$BASE_PYTHON" -m venv "$SPEC_ENV_DIR"
  SPEC_PYTHON="$SPEC_ENV_DIR/bin/python"
  "$SPEC_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
  "$SPEC_PYTHON" -m pip install numpy
  printf '%s\n' "$SPEC_PYTHON" > "$SPEC_ENV_DIR/python_bin.txt"
  "$SPEC_PYTHON" -m pip freeze > "$SPEC_ENV_DIR/resolved-requirements.txt"
  exit 0
fi
# uv is a standalone installer; using its binary does not share the old venv.
UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" && -x "$HOME/inkling-vllm-env/bin/uv" ]]; then
  UV_BIN="$HOME/inkling-vllm-env/bin/uv"
fi
if [[ "$MODEL_KIND" != inkling && -x "$HOME/loop-moe-env/bin/python" ]]; then
  if "$HOME/loop-moe-env/bin/python" -c 'import torch, triton, transformers, safetensors, einops, tiktoken, sentencepiece, blobfile, typeguard, numpy' >/dev/null 2>&1; then
    printf '[spec-setup] Reusing verified pre-installed IFM environment: %s\n' "$HOME/loop-moe-env"
    SPEC_PYTHON="$HOME/loop-moe-env/bin/python"
    XLLM_LOOP_DIR="${XLLM_LOOP_DIR:-$ROOT_DIR/.deps/xllm-loop}"
    XLLM_REV=755c7b3a91081fe0f83500eabd53bd2490b8b745
    if [[ -d "$XLLM_LOOP_DIR/.git" && "$(git -C "$XLLM_LOOP_DIR" rev-parse HEAD 2>/dev/null || true)" == "$XLLM_REV" ]]; then
      printf '[spec-setup] xllm-loop already pinned at %s (%s); skipping checkout (race-free)\n' "$XLLM_REV" "$XLLM_LOOP_DIR"
    else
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
    mkdir -p "$SPEC_ENV_DIR"
    printf '%s\n' "$SPEC_PYTHON" > "$SPEC_ENV_DIR/python_bin.txt"
    "$SPEC_PYTHON" -m pip freeze > "$SPEC_ENV_DIR/resolved-requirements.txt" 2>/dev/null || true
    printf 'Environment ready (reused): %s\n' "$HOME/loop-moe-env"
    exit 0
  fi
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
  "$SPEC_PYTHON" -m loop_spec.toolchain --headers-only \
    --deps-dir "$ROOT_DIR/.deps" --env-file "$SPEC_ENV_DIR/toolchain.env"
  source "$SPEC_ENV_DIR/toolchain.env"
  # Same locked versions, different transport. The commit-addressed vLLM URL in
  # the lock stays official and can reuse uv's completed shared download cache.
  PACKAGE_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
  export UV_CONCURRENT_DOWNLOADS=8
  printf '[spec-setup] Installing Linux/Python3.12 dependency lock via %s with official PyPI fallback (transformers 5.24.1)\n' "$PACKAGE_INDEX"
  if [[ -n "$UV_BIN" ]]; then
    # Prefer the mirror, but it may not yet contain a recent locked version
    # (e.g. torchcodec 1.0.0). All requirements are pinned, including transitives;
    # fallback changes the download source, never the required version.
    "${INSTALL[@]}" --index "$PACKAGE_INDEX" --default-index https://pypi.org/simple \
      --index-strategy unsafe-first-match -r requirements-loop-spec-inkling.lock.txt
  else
    "${INSTALL[@]}" --index-url "$PACKAGE_INDEX" --extra-index-url https://pypi.org/simple \
      -r requirements-loop-spec-inkling.lock.txt
  fi
  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" pip check --python "$SPEC_PYTHON"
  else
    "$SPEC_PYTHON" -m pip check
  fi
  "$SPEC_PYTHON" -m loop_spec.toolchain \
    --deps-dir "$ROOT_DIR/.deps" --env-file "$SPEC_ENV_DIR/toolchain.env"
  source "$SPEC_ENV_DIR/toolchain.env"
  "$SPEC_PYTHON" -c 'from loop_spec.preflight import inkling_capabilities; print(inkling_capabilities())'
else
  PACKAGE_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
  if [[ -n "$UV_BIN" ]]; then
    "${INSTALL[@]}" --index "$PACKAGE_INDEX" --default-index https://pypi.org/simple \
      --extra-index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}" \
      --index-strategy unsafe-first-match -r requirements-loop-spec-ifm.txt
  else
    "${INSTALL[@]}" -i "$PACKAGE_INDEX" --extra-index-url https://pypi.org/simple \
      --extra-index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}" \
      -r requirements-loop-spec-ifm.txt
  fi
  XLLM_LOOP_DIR="${XLLM_LOOP_DIR:-$ROOT_DIR/.deps/xllm-loop}"
  XLLM_REV=755c7b3a91081fe0f83500eabd53bd2490b8b745
  if [[ -d "$XLLM_LOOP_DIR/.git" && "$(git -C "$XLLM_LOOP_DIR" rev-parse HEAD 2>/dev/null || true)" == "$XLLM_REV" ]]; then
    printf '[spec-setup] xllm-loop already pinned at %s (%s); skipping checkout (race-free)\n' "$XLLM_REV" "$XLLM_LOOP_DIR"
  else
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
fi
printf '%s\n' "$SPEC_PYTHON" > "$SPEC_ENV_DIR/python_bin.txt"
if [[ -n "$UV_BIN" ]]; then
  "$UV_BIN" pip freeze --python "$SPEC_PYTHON" > "$SPEC_ENV_DIR/resolved-requirements.txt"
else
  "$SPEC_PYTHON" -m pip freeze > "$SPEC_ENV_DIR/resolved-requirements.txt"
fi
printf 'Environment ready: %s\n' "$SPEC_ENV_DIR"
