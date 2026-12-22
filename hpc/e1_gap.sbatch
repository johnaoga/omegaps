#!/bin/bash
# E1 rounding gap: 13 CP4IM sets x {cl, rl, pdt} x 5 relaxations x 10 seeds = 1950 runs.
# Most runs take seconds; mush, krkp and spli take a few minutes. 64 shards of ~30 runs each.
# Resubmitting skips finished runs. Merge afterwards:  cat results/e1/e1_*.jsonl > results/e1.jsonl
#SBATCH --job-name=e1_gap
#SBATCH --array=0-63
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
# #SBATCH --account=<your-account>
# #SBATCH --partition=<cpu-partition>
set -euo pipefail
source hpc/env.sh
mkdir -p results/e1
python relax/sweep.py --grid e1 --seeds 10 --data-dir data/cp4im \
  --shard "$SLURM_ARRAY_TASK_ID" --nshards 64 --threads 1 \
  --out "results/e1/e1_${SLURM_ARRAY_TASK_ID}.jsonl"
