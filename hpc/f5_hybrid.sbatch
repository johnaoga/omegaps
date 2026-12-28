#!/bin/bash
# F5: Rückert-Kramer target-driven moves as hybrid move types (H1: RK-burst kicks in our ILS; H2: RK walk + descent).
#   sbatch --array=0-389 --export=ALL,MODE=real    hpc/f5_hybrid.sbatch
#   sbatch --array=0-239 --export=ALL,MODE=planted hpc/f5_hybrid.sbatch
#   sbatch --array=0-389 --export=ALL,MODE=x2      hpc/f5_hybrid.sbatch   # X2 budget: 1 x 150 s, 6 methods
# needs results/f2/tune (F2 tuned RK noise)
#SBATCH --job-name=f5_hybrid
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f5_hybrid.py "$MODE" --index $SLURM_ARRAY_TASK_ID --out results/f5
