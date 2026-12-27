#!/bin/bash
# X1: scale study, one job = one method on one configuration (relax/x1_scale.py --list jobs).
# Needs data/x1 (relax/x1_data.py) and target/release/{omegaps,omegaps-ls}.
#   sbatch --array=0-1683 hpc/x1_scale.sbatch
#SBATCH --job-name=x1_scale
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/x1_scale.py --index $SLURM_ARRAY_TASK_ID --out results/x1
