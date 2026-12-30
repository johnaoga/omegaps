#!/bin/bash
# F2: fair Rückert-Kramer comparison on k-term DNF.
#   sbatch --array=0-16  --export=ALL,MODE=tune    hpc/f2_rk.sbatch   # 13 CP4IM + 4 planted families
#   sbatch --array=0-129 --export=ALL,MODE=real    hpc/f2_rk.sbatch   # after tune
#   sbatch --array=0-239 --export=ALL,MODE=planted hpc/f2_rk.sbatch   # after tune
#SBATCH --job-name=f2_rk
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f2_rk.py "$MODE" --index $SLURM_ARRAY_TASK_ID --out results/f2
