#!/bin/bash
# E5 gradient side with alpha-gates: 13 sets x {cl, rl} soft x 5 seeds x 10 folds = 1300 runs.
#SBATCH --job-name=e5s_grad
#SBATCH --array=0-31
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
mkdir -p results/e5s
python relax/sweep.py --grid e5s --seeds 5 --data-dir data/cp4im --shard $SLURM_ARRAY_TASK_ID --nshards 32 \
  --threads 1 --out results/e5s/e5s_${SLURM_ARRAY_TASK_ID}.jsonl
