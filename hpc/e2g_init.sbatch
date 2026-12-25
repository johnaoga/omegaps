#!/bin/bash
# E2 gradient side: exact relaxation + T1 + polish on the 65 E2 circuits,
# 4 initialisations (uniform 0.15, prototype 0.1/0.3/0.5) x 10 seeds = 2600 runs in 64 shards.
#SBATCH --job-name=e2g_init
#SBATCH --array=0-63
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
mkdir -p results/e2g
python relax/sweep.py --grid e2g --seeds 10 --data-dir data/cp4im \
  --shard "$SLURM_ARRAY_TASK_ID" --nshards 64 --threads 1 \
  --out "results/e2g/e2g_${SLURM_ARRAY_TASK_ID}.jsonl"
