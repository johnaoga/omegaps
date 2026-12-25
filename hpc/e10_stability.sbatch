#!/bin/bash
# E10 stability and test accuracy: 13 sets x {cl, rl} x {exact, wthresh} x 10 seeds x 10 CV folds
# (omegaps' stratified split, seed 42) = 5200 runs in 128 shards. Resubmitting skips done runs.
#SBATCH --job-name=e10_stab
#SBATCH --array=0-127
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
# #SBATCH --account=<your-account>
# #SBATCH --partition=<cpu-partition>
set -euo pipefail
source hpc/env.sh
mkdir -p results/e10
python relax/sweep.py --grid e10 --seeds 10 --data-dir data/cp4im \
  --shard "$SLURM_ARRAY_TASK_ID" --nshards 128 --threads 1 \
  --out "results/e10/e10_${SLURM_ARRAY_TASK_ID}.jsonl"
