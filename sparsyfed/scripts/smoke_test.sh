#!/usr/bin/env bash
# Small CPU check for SparsyFed. It does NOT reproduce paper numbers.
# It checks that 2 clients train for 2 rounds, the server aggregates and the
# run finishes without an error, for the three paper variants, and that W&B
# logging works (offline, nothing is uploaded).
# Usage (from anywhere):  bash sparsyfed/scripts/smoke_test.sh
# Optional: DATA_ROOT=/path/to/data (default: <repo>/data)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${DATA_ROOT:-$(cd .. && pwd)/data}"
LOG_DIR="$(mktemp -d)"
export WANDB_DIR="$LOG_DIR" WANDB_SILENT=true HYDRA_FULL_ERROR=1

COMMON=(dataset.num_classes=10 dataset.num_clients=50
        dataset.dataset_dir="$DATA_ROOT"
        dataset.partition_dir="$LOG_DIR/partitions"
        fed.num_total_clients=50 fed.num_rounds=2
        fed.num_clients_per_round=2 fed.num_evaluate_clients_per_round=2
        fed.cpus_per_client=2 fed.gpus_per_client=0
        task.fit_config.run_config.epochs=1
        strategy=fedavgNZ task.alpha=1.25 task.sparsity=0.95
        use_wandb=true wandb.setup.mode=offline
        hydra.run.dir="$LOG_DIR/hydra/\${now:%H-%M-%S}")

echo "== partitions (50 clients, LDA alpha 0.5, seed 5)"
python -m project.task.cifar_resnet18.dataset_preparation "${COMMON[@]}" >"$LOG_DIR/partitions.log" 2>&1   || { tail -n 40 "$LOG_DIR/partitions.log"; echo "FAIL: partitions"; exit 1; }

run() {
  local name="$1"; shift
  local log="$LOG_DIR/$name.log"
  echo "== $name"
  if ! python -m project.main --config-name=cifar_resnet18 "${COMMON[@]}" "$@" >"$log" 2>&1; then
    tail -n 60 "$log"; echo "FAIL: $name (log: $log)"; exit 1
  fi
  grep -q "evaluate_round 2 received 2 results and 0 failures" "$log"     || { echo "FAIL: $name did not finish round 2 (log: $log)"; exit 1; }
  echo "   ok: $(grep -o "metrics_centralized {'test_accuracy': [^]]*]" "$log" | tail -n 1)"
}

run sparsyfed       task.train_structure=CIFAR_RN18 task.transport_compression.enabled=false task.transport_compression.compress_uplink=false
run sparsyfed_csr   task.train_structure=CIFAR_RN18_PRUNE task.transport_compression.enabled=true task.transport_compression.compress_uplink=true
run sparsyfed_prune task.train_structure=CIFAR_RN18_PRUNE task.transport_compression.enabled=false task.transport_compression.compress_uplink=false

echo "All SparsyFed smoke tests passed. Logs: $LOG_DIR"
