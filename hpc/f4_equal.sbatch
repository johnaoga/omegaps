#!/bin/bash
# F4: X8 at equal time (every method gets the gradient variant's time) with F1-style gate kicks
# for the scoring-system local search.   sbatch --array=0-399 hpc/f4_equal.sbatch
#SBATCH --job-name=f4_equal
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/x8_breadth.py --equal-time --index $SLURM_ARRAY_TASK_ID --out results/f4
