#!/usr/bin/env bash
# 手动运行第一阶段（Phase 1）单卡或多卡并行实验的便捷脚本。
# 用法示例：
#   bash scripts/run_phase1_manual.sh e1_inkling
#   bash scripts/run_phase1_manual.sh trace_inkling
#   bash scripts/run_phase1_manual.sh ifm_ouro
#   bash scripts/run_phase1_manual.sh ifm_huginn
#   bash scripts/run_phase1_manual.sh all_parallel   # 在空闲多卡上并行拉起全部 4 项
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TASK="${1:-}"
if [[ -z "$TASK" ]]; then
  echo "Usage: bash scripts/run_phase1_manual.sh <e1_inkling|trace_inkling|ifm_ouro|ifm_huginn|all_parallel>" >&2
  exit 2
fi

run_one() {
  local name="$1"
  local cfg="$2"
  echo "[phase1-manual] Starting $name with CONFIG_PATH=$cfg"
  CONFIG_PATH="$ROOT_DIR/$cfg" bash scripts/run_experiment.sh
}

case "$TASK" in
  e1_inkling)
    run_one "e1_inkling" "configs/loop_spec/phase1_e1_inkling.json"
    ;;
  trace_inkling)
    run_one "trace_inkling" "configs/loop_spec/phase1_trace_inkling.json"
    ;;
  ifm_ouro)
    run_one "ifm_ouro" "configs/loop_spec/phase1_ifm_ouro.json"
    ;;
  ifm_huginn)
    run_one "ifm_huginn" "configs/loop_spec/phase1_ifm_huginn.json"
    ;;
  all_parallel)
    LOG_DIR="${OUT_DIR:-$HOME/phase1_manual_logs/$(date +%Y%m%d-%H%M%S)}"
    mkdir -p "$LOG_DIR"
    echo "[phase1-manual] Launching all 4 Phase 1 tracks in parallel; logs in $LOG_DIR"
    CONFIG_PATH="$ROOT_DIR/configs/loop_spec/phase1_e1_inkling.json" bash scripts/run_experiment.sh > "$LOG_DIR/e1_inkling.log" 2>&1 &
    PID1=$!
    sleep 2
    CONFIG_PATH="$ROOT_DIR/configs/loop_spec/phase1_trace_inkling.json" bash scripts/run_experiment.sh > "$LOG_DIR/trace_inkling.log" 2>&1 &
    PID2=$!
    sleep 2
    CONFIG_PATH="$ROOT_DIR/configs/loop_spec/phase1_ifm_ouro.json" bash scripts/run_experiment.sh > "$LOG_DIR/ifm_ouro.log" 2>&1 &
    PID3=$!
    sleep 2
    CONFIG_PATH="$ROOT_DIR/configs/loop_spec/phase1_ifm_huginn.json" bash scripts/run_experiment.sh > "$LOG_DIR/ifm_huginn.log" 2>&1 &
    PID4=$!
    echo "[phase1-manual] PIDs: e1_inkling=$PID1 trace_inkling=$PID2 ifm_ouro=$PID3 ifm_huginn=$PID4"
    wait "$PID1" "$PID2" "$PID3" "$PID4"
    echo "[phase1-manual] All 4 Phase 1 tracks completed."
    ;;
  *)
    echo "Unknown task: $TASK" >&2
    exit 2
    ;;
esac
