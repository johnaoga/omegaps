#!/bin/bash
# X7: MDL probabilistic rule lists: greedy, B&B, local search, lifted gradient (14 datasets).
#   sbatch --array=0-13 hpc/x7_mdl.sbatch
#SBATCH --job-name=x7_mdl
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/x7_mdl.py --index $SLURM_ARRAY_TASK_ID --out results/x7
