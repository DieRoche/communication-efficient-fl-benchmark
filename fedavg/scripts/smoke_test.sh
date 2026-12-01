#!/usr/bin/env bash
# Small CPU check for fedavg / FedGTS. It does NOT reproduce paper numbers.
# It checks that:
#   - the unit tests pass,
#   - every compression mode starts, trains 2 clients for 2 rounds,
#     aggregates on the server and finishes without an error,
#   - the FLOPs report has one row per round with positive values,
#   - W&B logging works (offline, nothing is uploaded).
# Usage (from anywhere):  bash fedavg/scripts/smoke_test.sh
# Optional: DATA_ROOT=/path/to/data (default: <repo>/data)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${DATA_ROOT:-$(cd .. && pwd)/data}"
LOG_DIR="$(mktemp -d)"
export WANDB_DIR="$LOG_DIR" WANDB_SILENT=true

COMMON=(--dataset cifar10 --data_root "$DATA_ROOT"
        --n_client 50 --client_fraction 0.04   # 2 active clients
        --n_epoch 2 --n_client_epoch 1
        --device cpu
        --wandb_enabled true --wandb_mode offline)

echo "== unit tests"
python -m pytest -q tests

run() {
  local name="$1"; shift
  local log="$LOG_DIR/$name.log"
  echo "== $name"
  rm -f output/round_flops_metrics.csv
  if ! python main.py "${COMMON[@]}" "$@" >"$log" 2>&1; then
    tail -n 40 "$log"; echo "FAIL: $name (log: $log)"; exit 1
  fi
  grep -q "^Round 2," "$log" || { echo "FAIL: $name did not reach round 2"; exit 1; }
  grep -q "Training complete." "$log" || { echo "FAIL: $name did not finish"; exit 1; }
  python - <<'PY'
import csv, sys
rows = list(csv.DictReader(open("output/round_flops_metrics.csv")))
assert len(rows) >= 2, f"expected >= 2 FLOPs rows, got {len(rows)}"
for r in rows:
    assert float(r["round_flops"]) > 0, f"round_flops not positive: {r}"
PY
  echo "   ok: round 2, $(grep '^Round 2,' "$log" | grep -o 'Server Acc: .*')"
}

run fedavg_dense
run fedgts_automatic   --enable_sparse_masking --sparsity_rate 0.95 --sparsity_compression Automatic
run masking_dense      --enable_sparse_masking --sparsity_rate 0.95 --sparsity_compression dense
run masking_csr        --enable_sparse_masking --sparsity_rate 0.95 --sparsity_compression CSR
run masking_bitmask    --enable_sparse_masking --sparsity_rate 0.95 --sparsity_compression bitmask_values
run bitmask_fp16       --enable_sparse_masking --sparsity_rate 0.95 --sparsity_compression bitmask_values --quantization_bits 16
run bitmask_int8       --enable_sparse_masking --sparsity_rate 0.95 --sparsity_compression bitmask_values --quantization_bits 8
run csr_dynamic_quant  --enable_sparse_masking --sparsity_rate 0.95 --sparsity_compression CSR --dynamic_quantization

echo "All fedavg smoke tests passed. Logs: $LOG_DIR"
