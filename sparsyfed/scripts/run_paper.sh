#!/bin/bash
#SBATCH --job-name=sparsyfed_paper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=30G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
# Paper configuration for SparsyFed (CIFAR-10/100, ResNet-18).
# Submit from the repository root:  sbatch sparsyfed/scripts/run_paper.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}/sparsyfed"
mkdir -p logs

# Activate the environment for this method (see README). Example:
# module load mamba
# micromamba activate <your-env>
# With Poetry:  poetry install  (once), then prefix the python call with "poetry run".

# ---- Choose ONE line in each block: uncomment it and comment the others ----

NUM_CLASSES=10        # CIFAR-10  (sparsity 0.95)
# NUM_CLASSES=100     # CIFAR-100 (sparsity 0.50)

CLIENTS_PER_ROUND=10   # 10 active clients per round (out of 100)
# CLIENTS_PER_ROUND=50
# CLIENTS_PER_ROUND=100

VARIANT=sparsyfed          # SparsyFed, no encoding
# VARIANT=sparsyfed_csr    # SparsyFed + CSR encoding of the uplink
# VARIANT=sparsyfed_prune  # SparsyFed prune training, no encoding (CIFAR-10, 10 clients)

N_REPEATS=10
DATA_ROOT="$(cd .. && pwd)/data"

if [ "$NUM_CLASSES" = 10 ]; then SPARSITY=0.95; MIN_TENSOR=1024; else SPARSITY=0.5; MIN_TENSOR=128; fi

COMMON=(dataset.num_classes="$NUM_CLASSES" dataset.num_clients=100
        dataset.dataset_dir="$DATA_ROOT"
        fed.num_total_clients=100
        fed.num_clients_per_round="$CLIENTS_PER_ROUND"
        fed.num_evaluate_clients_per_round="$CLIENTS_PER_ROUND"
        strategy=fedavgNZ task.alpha=1.25 task.sparsity="$SPARSITY"
        use_wandb=true wandb.setup.mode=online)

case "$VARIANT" in
  sparsyfed)
    EXTRA=(task.train_structure=CIFAR_RN18 task.transport_compression.enabled=false
           task.transport_compression.compress_uplink=false) ;;
  sparsyfed_csr)
    EXTRA=(task.train_structure=CIFAR_RN18_PRUNE task.transport_compression.enabled=true
           task.transport_compression.compress_uplink=true
           task.transport_compression.compress_downlink=false
           task.transport_compression.min_tensor_size="$MIN_TENSOR") ;;
  sparsyfed_prune)
    EXTRA=(task.train_structure=CIFAR_RN18_PRUNE task.transport_compression.enabled=false
           task.transport_compression.compress_uplink=false
           task.transport_compression.min_tensor_size=128) ;;
esac

# Create the client partitions once (skipped if they already exist).
python -m project.task.cifar_resnet18.dataset_preparation --config-name=cifar_resnet18 "${COMMON[@]}"

for i in $(seq 1 "$N_REPEATS"); do
  echo "== $VARIANT CIFAR-$NUM_CLASSES clients=$CLIENTS_PER_ROUND repeat $i/$N_REPEATS"
  python -m project.main --config-name=cifar_resnet18 "${COMMON[@]}" "${EXTRA[@]}"
done
