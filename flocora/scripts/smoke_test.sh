#!/usr/bin/env bash
# Small CPU check for FLoCoRA. It does NOT reproduce paper numbers.
# It checks that 2 Ray clients train LoRA adapters for 2 rounds, the server
# aggregates them and the run finishes without an error, and that W&B
# logging works (offline, nothing is uploaded).
# Usage (from anywhere):  bash flocora/scripts/smoke_test.sh
# Optional: DATA_ROOT=/path/to/data (default: <repo>/data)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${DATA_ROOT:-$(cd .. && pwd)/data}"
LOG_DIR="$(mktemp -d)"
export WANDB_DIR="$LOG_DIR" WANDB_SILENT=true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

log="$LOG_DIR/flocora.log"
echo "== flocora (fedlora, r=32)"
if ! python main_ray.py --dataset cifar10 --dataset_path "$DATA_ROOT" \
    --model resnet18 --feature_maps 64 --batchn \
    --num_clients 50 --samp_rate 0.04 --alpha 0.5 --val_ratio 0.2 \
    --num_rounds 2 --cl_epochs 1 --cl_bs 128 --cl_lr 0.01 \
    --strategy fedlora --lora_r 32 --lora_alpha 512 --lora_ablation_mode 2 \
    --only_cpu --ray_gpu 0 --ray_cpu 2 --nworkers 0 \
    --path_results "$LOG_DIR/results/" \
    --wandb --wandb_mode offline >"$log" 2>&1; then
  tail -n 60 "$log"; echo "FAIL: flocora (log: $log)"; exit 1
fi
grep -q "Run finished 2 round(s)" "$log" || { echo "FAIL: flocora did not finish 2 rounds (log: $log)"; exit 1; }
grep -q "communication_lora_size_round_clients" "$log" || { echo "FAIL: no LoRA traffic metric (log: $log)"; exit 1; }
echo "   ok: $(grep -o 'Run finished 2 round(s).*' "$log")"
echo "All FLoCoRA smoke tests passed. Logs: $LOG_DIR"
