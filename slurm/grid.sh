#!/bin/bash -l
#SBATCH --job-name=hw-grid
#SBATCH --time=0-03:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
# Array job: line N+1 of the grid file holds the train.py arguments for task N.
set -eo pipefail   # no -u: module and activate scripts can reference unset variables
module load StdEnv/2023 python/3.11 scipy-stack
source ~/envs/hwbci/bin/activate
cd "$SLURM_SUBMIT_DIR"
GRID_FILE="$1"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$GRID_FILE")
echo "task $SLURM_ARRAY_TASK_ID: $ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python train.py $ARGS
