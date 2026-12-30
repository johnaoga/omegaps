#!/bin/bash
# E9b: train with K in {10, 20} patterns, prune to k = 5, polish; planted-model recovery on the E9 N axis.
#SBATCH --job-name=e9b_prune
#SBATCH --array=0-41
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/e9_prune.py --index $SLURM_ARRAY_TASK_ID --out results/e9b
