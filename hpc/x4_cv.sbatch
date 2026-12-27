#!/bin/bash
# X4: E5 rerun with local-search models, inner-CV choice of k / lambda, gate with <= 10 items.
#   sbatch --array=0-779 hpc/x4_cv.sbatch
#SBATCH --job-name=x4_cv
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/x4_cv.py --data-dir data/cp4im --index $SLURM_ARRAY_TASK_ID --out results/x4
