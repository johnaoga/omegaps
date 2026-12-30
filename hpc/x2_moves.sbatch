#!/bin/bash
# X2: move sets x starts on the 65 circuits, 150 s per run; one job = one (circuit, seed).
#   sbatch --array=0-649 hpc/x2_moves.sbatch
#SBATCH --job-name=x2_moves
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/x2_moves.py --data-dir data/cp4im --budget 150 --index $SLURM_ARRAY_TASK_ID --out results/x2
