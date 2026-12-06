#!/bin/bash -l
#SBATCH --job-name=hw-train
#SBATCH --time=0-03:00
#SBATCH --output=slurm_logs/%x-%j.out
# One run; arguments go straight to train.py.
# Account, GPU, memory and CPUs are passed on the sbatch command line (cluster-specific).
set -eo pipefail   # no -u: module and activate scripts can reference unset variables
module load StdEnv/2023 python/3.11 scipy-stack
source ~/envs/hwbci/bin/activate
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python train.py "$@"
