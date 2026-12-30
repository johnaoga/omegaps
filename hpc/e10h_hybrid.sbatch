#!/bin/bash
# E10 follow-up: the two-phase hybrid (weighted threshold, then exact) on the E10 CV grid, 2600 runs.
#SBATCH --job-name=e10h_hybrid
#SBATCH --array=0-31
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
mkdir -p results/e10h
python relax/sweep.py --grid e10h --seeds 10 --data-dir data/cp4im --shard $SLURM_ARRAY_TASK_ID --nshards 32 --threads 1 \
  --out results/e10h/e10h_${SLURM_ARRAY_TASK_ID}.jsonl
