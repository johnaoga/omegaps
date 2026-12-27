#!/bin/bash
# X3: HiGHS warm-started from the greedy model. Run `python relax/x3_mip.py prep` first.
#   sbatch --array=0-94 hpc/x3_highs.sbatch    (0-64: 65 circuits, 1 h x 4 threads; 65-94: E9 N <= 1e5, 600 s x 1)
#SBATCH --job-name=x3_highs
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/x3_mip.py highs --index $SLURM_ARRAY_TASK_ID --out results/x3
