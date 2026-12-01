#!/bin/bash
#SBATCH --job-name=fedqclip_paper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=30G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
# Paper configuration for FedQClip (8-bit, CIFAR-10/100, ResNet-18).
# Submit from the repository root:  sbatch fedqclip/scripts/run_paper.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}/fedqclip"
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

for i in $(seq 1 "$N_REPEATS"); do
  echo "== FedQClip $DATASET fraction=$CLIENT_FRACTION repeat $i/$N_REPEATS"
  python FedQClip.py --dataset "$DATASET" --data_root "$DATA_ROOT" --model resnet     --n_client 100 --client_fraction "$CLIENT_FRACTION" --dirichlet 0.5     --n_epoch 100 --n_client_epoch 5 --batch_size 128 --lr 0.01 --train_frac 0.8     --quantize true --bit 8 --gamma_c 10 --gamma_s 1e6     --wandb_enabled true --wandb_mode online
done
