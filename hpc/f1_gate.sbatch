#!/bin/bash
# F1: gate-kick restarts. MODE=x5 (array 0-89: alpha-gate arm of X5, 3 x 20 s)
#                         MODE=x2 (array 0-259: the 26 alpha-gate circuits of X2, 150 s per run)
#   sbatch --array=0-89  --export=ALL,MODE=x5 hpc/f1_gate.sbatch
#   sbatch --array=0-259 --export=ALL,MODE=x2 hpc/f1_gate.sbatch
#SBATCH --job-name=f1_gate
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
if [ "$MODE" = x5 ]; then
  python relax/x5_mofn.py planted --index $SLURM_ARRAY_TASK_ID --alpha-only --gate-kick --out results/f1/x5
else
  python relax/x2_moves.py --data-dir data/cp4im --budget 150 --soft-only --gate-kick \
    --moves flips swaps full --index $SLURM_ARRAY_TASK_ID --out results/f1/x2
fi
