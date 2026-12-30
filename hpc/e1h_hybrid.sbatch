#!/bin/bash
# E1 follow-up: two-phase hybrid (weighted threshold for 70% of epochs, then exact) on the E1 grid,
# 13 sets x {cl, rl, pdt} x 10 seeds = 390 runs in 16 shards. Resubmitting skips finished runs.
#SBATCH --job-name=e1h_hybrid
#SBATCH --array=0-15
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
mkdir -p results/e1h
python relax/sweep.py --grid e1h --seeds 10 --data-dir data/cp4im \
  --shard "$SLURM_ARRAY_TASK_ID" --nshards 16 --threads 1 \
  --out "results/e1h/e1h_${SLURM_ARRAY_TASK_ID}.jsonl"
