#!/bin/bash -l
#SBATCH --job-name=hw-debug
#SBATCH --time=0-00:30
#SBATCH --output=slurm_logs/%x-%j.out
# Run any Python script of this repo on a GPU node: sbatch ... slurm/run.sh debug_nan.py --run runs/...
set -eo pipefail   # no -u: module and activate scripts can reference unset variables
module load StdEnv/2023 python/3.11 scipy-stack
source ~/envs/hwbci/bin/activate
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$@"
