#!/bin/bash
# F3: escape local-search traps. 390 jobs: 0-299 X1 real configs (one variant each), 300-389 X2 alpha circuits.
#   sbatch --array=0-389 hpc/f3_traps.sbatch
#SBATCH --job-name=f3_traps
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f3_traps.py --index $SLURM_ARRAY_TASK_ID --out results/f3
