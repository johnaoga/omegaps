#!/bin/bash
# E14: alpha-gates in cl vs rl: hard, soft from scratch, soft warm-started from the hard model (CV).
#SBATCH --job-name=e14_alpha
#SBATCH --array=0-63
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
mkdir -p results/e14
python relax/e14_alpha.py --data-dir data/cp4im --seeds 5 --shard $SLURM_ARRAY_TASK_ID --nshards 64 --out results/e14/e14_${SLURM_ARRAY_TASK_ID}.jsonl
