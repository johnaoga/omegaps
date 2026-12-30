#!/bin/bash
# X6: E14 (hard vs alpha-gate circuits, cl / rl, 5 seeds x 10 folds) on the 24 new datasets of data/x6.
#   sbatch --array=0-63 hpc/x6_e14.sbatch
#SBATCH --job-name=x6_e14
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DS=$(ls data/x6/*.dat | xargs -n1 basename | sed 's/\.dat$//' | sort | paste -sd,)
mkdir -p results/x6/e14
python relax/e14_alpha.py --data-dir data/x6 --datasets $DS --seeds 5 --shard $SLURM_ARRAY_TASK_ID --nshards 64 \
  --out results/x6/e14/e14_${SLURM_ARRAY_TASK_ID}.jsonl
