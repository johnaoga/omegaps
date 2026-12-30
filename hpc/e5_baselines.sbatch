#!/bin/bash
# E5 baselines: 13 sets x 9 methods (ripper corels brs greedyrl cart3 cart5 drnet rlnet5 rlnet10),
# omegaps 10-fold CV split, 30 min per fold. Resubmitting skips finished folds.
#SBATCH --job-name=e5_base
#SBATCH --array=0-116
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
METHODS=(ripper corels brs greedyrl cart3 cart5 drnet rlnet5 rlnet10)
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 9))]}; me=${METHODS[$((i % 9))]}
export BASELINES_DIR=$ROOT/build_deps
mkdir -p results/e5
python relax/e5_baselines.py --data data/cp4im/$ds.dat --method $me --timeout 1800 \
  --out results/e5/${ds}_${me}.jsonl
