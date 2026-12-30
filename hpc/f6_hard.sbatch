#!/bin/bash
# F6: gradient (k, 2k pruned) against the hybrid on hard planted DNFs, N up to 1e6, equal CPU time.
#   sbatch --array=0-119 hpc/f6_hard.sbatch
#SBATCH --job-name=f6_hard
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f6_hard.py --index $SLURM_ARRAY_TASK_ID --out results/f6
