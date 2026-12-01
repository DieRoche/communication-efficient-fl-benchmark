#!/bin/bash
#SBATCH --job-name=flocora_paper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=30G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
# Paper configuration for FLoCoRA (LoRA r=32, CIFAR-10/100, ResNet-18).
# Submit from the repository root:  sbatch flocora/scripts/run_paper.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}/flocora"
mkdir -p logs

# Activate the environment for this method (see README). Example:
# module load mamba
# micromamba activate <your-env>

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# ---- Choose ONE line in each block: uncomment it and comment the others ----

DATASET=cifar10
# DATASET=cifar100

CLIENT_FRACTION=0.1   # 10 active clients per round (out of 100)
# CLIENT_FRACTION=0.5 # 50 active clients per round
# CLIENT_FRACTION=1.0 # 100 active clients per round

N_REPEATS=10
DATA_ROOT="$(cd .. && pwd)/data"

for i in $(seq 1 "$N_REPEATS"); do
  echo "== FLoCoRA $DATASET samp_rate=$CLIENT_FRACTION repeat $i/$N_REPEATS"
  python main_ray.py --dataset "$DATASET" --dataset_path "$DATA_ROOT"     --model resnet18 --feature_maps 64 --batchn     --num_clients 100 --samp_rate "$CLIENT_FRACTION" --alpha 0.5 --val_ratio 0.2     --num_rounds 100 --cl_epochs 5 --cl_bs 128 --cl_lr 0.01 --cl_mmt 0 --cl_wd 0     --strategy fedlora --lora_r 32 --lora_alpha 512 --lora_ablation_mode 2     --wandb --wandb_mode online
done
