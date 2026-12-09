#!/usr/bin/env bash
# Source this file; it never downloads assets or starts an experiment.
export LOOP_COMPARE_ROOT="${LOOP_COMPARE_ROOT:-$HOME/loop-compare-a800}"
export MODEL_DIR="$LOOP_COMPARE_ROOT/models"
export DATASET_DIR="$LOOP_COMPARE_ROOT/datasets"
export STORAGE_BASE="$LOOP_COMPARE_ROOT/artifacts"
export XLLM_LOOP_DIR="$LOOP_COMPARE_ROOT/xllm-loop"
export HF_HOME="$LOOP_COMPARE_ROOT/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
if [[ -f "$LOOP_COMPARE_ROOT/migration/toolchain.env" ]]; then
  # The system Python 3.12 needs these local headers for Triton JIT.
  source "$LOOP_COMPARE_ROOT/migration/toolchain.env"
fi
export IFM_PYTHON="$LOOP_COMPARE_ROOT/envs/ifm/bin/python"
export INKLING_PYTHON="$LOOP_COMPARE_ROOT/envs/inkling/bin/python"
# Select one interpreter explicitly; the two environments have different ABIs.
use_ifm_compare_env() {
  export PATH="$LOOP_COMPARE_ROOT/envs/ifm/bin:$PATH"
}
use_inkling_compare_env() {
  export PATH="$LOOP_COMPARE_ROOT/envs/inkling/bin:$PATH"
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
}
