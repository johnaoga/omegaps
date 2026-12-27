#!/bin/bash
# X3 greedy baselines, one instance per task (65 circuits + 42 E9 instances); then run prep.
#   sbatch --array=0-106 hpc/x3_greedy.sbatch
#SBATCH --job-name=x3_greedy
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/x3_mip.py greedy --index $SLURM_ARRAY_TASK_ID --out results/x3
