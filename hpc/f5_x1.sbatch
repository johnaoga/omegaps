#!/bin/bash
# F5, X1 part: portfolio hybrid and RK walk on X1's 38 configurations x 10 seeds at X1 budgets (lemaitre4: data/x1).
#   sbatch --array=0-759 hpc/f5_x1.sbatch
#SBATCH --job-name=f5_x1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f5_x1.py --index $SLURM_ARRAY_TASK_ID --out results/f5x1
