#!/bin/bash
# E12: size against accuracy, k in {1,2,3,5,10} for cl, rl, cl-soft on the CV split (model sizes logged).
#SBATCH --job-name=e12_size
#SBATCH --array=0-127
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
mkdir -p results/e12
python relax/sweep.py --grid e12 --seeds 5 --data-dir data/cp4im --shard $SLURM_ARRAY_TASK_ID --nshards 128 --threads 1 \
  --out results/e12/e12_${SLURM_ARRAY_TASK_ID}.jsonl
