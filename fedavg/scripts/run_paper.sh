#!/bin/bash
#SBATCH --job-name=fedavg_paper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=30G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
# Paper configuration for FedAvg and FedGTS (CIFAR-10/100, ResNet-18).
# Submit from the repository root:  sbatch fedavg/scripts/run_paper.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}/fedavg"
mkdir -p logs

# Activate the environment for this method (see README). Example:
# module load mamba
# micromamba activate <your-env>

# ---- Choose ONE line in each block: uncomment it and comment the others ----

DATASET=cifar10
# DATASET=cifar100

CLIENT_FRACTION=0.1   # 10 active clients per round (out of 100)
# CLIENT_FRACTION=0.5 # 50 active clients per round
# CLIENT_FRACTION=1.0 # 100 active clients per round

N_REPEATS=10
DATA_ROOT="$(cd .. && pwd)/data"

VARIANT=fedavg      # FedAvg, dense updates
# VARIANT=fedgts    # FedGTS: global 95 % sparsification + automatic encoding

COMMON=(--dataset "$DATASET" --data_root "$DATA_ROOT" --model resnet
        --n_client 100 --client_fraction "$CLIENT_FRACTION" --dirichlet 0.5
        --n_epoch 100 --n_client_epoch 5 --batch_size 128 --lr 0.01
        --train_frac 0.8 --seed 5
        --wandb_enabled true --wandb_mode online)

if [ "$VARIANT" = fedgts ]; then
  EXTRA=(--enable_sparse_masking --sparsity_rate 0.95 --sparsity_min_density 0
         --sparsity_compression Automatic
         --automatic_csr_sparsity_threshold 0.90
         --automatic_bitmask_sparsity_threshold 0.85
         --automatic_min_tensor_size 1024
         --flops_count_method profiler)
else
  EXTRA=()
fi

for i in $(seq 1 "$N_REPEATS"); do
  echo "== $VARIANT $DATASET fraction=$CLIENT_FRACTION repeat $i/$N_REPEATS"
  python main.py "${COMMON[@]}" "${EXTRA[@]}"
done
