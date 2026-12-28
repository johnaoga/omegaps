#!/bin/bash
# F7: gates against itemsets at equal size, tuned k and lambda, 37 datasets (13 CP4IM + 24 X6).
#   sbatch --array=0-1479 --time=02:00:00 --export=ALL,MODE=circ  hpc/f7_size.sbatch
#   sbatch --array=0-369  --time=08:00:00 --export=ALL,MODE=trees hpc/f7_size.sbatch
#SBATCH --job-name=f7_size
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f7_size.py "$MODE" --index $SLURM_ARRAY_TASK_ID --out results/f7
