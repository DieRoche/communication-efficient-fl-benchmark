#!/usr/bin/env bash
# Small CPU check for FedQClip. It does NOT reproduce paper numbers.
# It checks that 2 clients train for 2 rounds, the server aggregates and the
# run finishes without an error, with and without quantization, and that
# W&B logging works (offline, nothing is uploaded).
# Usage (from anywhere):  bash fedqclip/scripts/smoke_test.sh
# Optional: DATA_ROOT=/path/to/data (default: <repo>/data)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${DATA_ROOT:-$(cd .. && pwd)/data}"
LOG_DIR="$(mktemp -d)"
export WANDB_DIR="$LOG_DIR" WANDB_SILENT=true

COMMON=(--dataset cifar10 --data_root "$DATA_ROOT"
        --n_client 50 --client_fraction 0.04   # 2 active clients
        --n_epoch 2 --n_client_epoch 1
        --num_workers 0 --device cpu
        --wandb_enabled true --wandb_mode offline)

run() {
  local name="$1"; shift
  local log="$LOG_DIR/$name.log"
  echo "== $name"
  if ! python FedQClip.py "${COMMON[@]}" "$@" >"$log" 2>&1; then
    tail -n 40 "$log"; echo "FAIL: $name (log: $log)"; exit 1
  fi
  grep -q "^Round 2, Clients Val Acc" "$log" || { echo "FAIL: $name did not reach round 2"; exit 1; }
  echo "   ok: $(grep '^Round 2, Clients Val Acc' "$log")"
}

run fedqclip_8bit  --quantize true --bit 8
run fedqclip_fp32  --quantize false

echo "All FedQClip smoke tests passed. Logs: $LOG_DIR"
