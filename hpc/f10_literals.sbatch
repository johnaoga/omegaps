#!/bin/bash
# F10: BoolXAI against our search under the same total limit on literals (omegaps-ls --max-total).
#   sbatch --array=0-779 hpc/f10_literals.sbatch     # 13 CP4IM x L in {5,10,15,20,30,50} x 10 seeds, 4 x 150 s each
#   python relax/f10_literals.py summary --out results/f10
#SBATCH --job-name=f10_literals
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python relax/f10_literals.py run --index $SLURM_ARRAY_TASK_ID --out results/f10
