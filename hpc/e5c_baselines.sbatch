#!/bin/bash
# E5c: DiBRL (our reimplementation from the PAKDD 2026 paper, no public code; 32+32 and 8+8 logic
# units) and RuleNaps (authors' code, github s8lu/rulenaps tag KDD, in build_deps/rulenaps) adapted
# to classification through rules with a label consequent.
#SBATCH --job-name=e5c_baselines
#SBATCH --array=0-38
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
METHODS=(dibrl dibrl8 rulenaps-car)
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 3))]}; me=${METHODS[$((i % 3))]}
export BASELINES_DIR=$ROOT/build_deps
mkdir -p results/e5
python relax/e5_baselines.py --data data/cp4im/$ds.dat --method $me --timeout 1800 \
  --out results/e5/${ds}_${me}.jsonl
