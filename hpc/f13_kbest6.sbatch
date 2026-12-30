#!/bin/bash
# F13 kbest6: k in {2,3,5,8,10} (random starts, portfolio) plus k = L from the empty start, one budget split
# over the settings; budgets 150 s, 2 s and BRCG's own time per cell.
#   sbatch --array=0-779 hpc/f13_kbest6.sbatch
#SBATCH --job-name=f13_kbest6
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f13_empty.py kbest6 --index $SLURM_ARRAY_TASK_ID --out results/f13 --f12 results/f12
