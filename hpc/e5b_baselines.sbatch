#!/bin/bash
# E5b: baselines from the literature review: predictive checklists (authors' MIP, CBC, <= 10 items,
# 600 s per fold) and Logic of Hypotheses (authors' AndOrModel as a 5- or 64-term DNF).
# Needs build_deps/predictive_checklists, build_deps/LoH and python-mip 1.14.2 (later CBC builds
# lack the progress callback the checklist code uses).
#SBATCH --job-name=e5b_baselines
#SBATCH --array=0-38
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
METHODS=(checklist loh5 loh64)
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 3))]}; me=${METHODS[$((i % 3))]}
export BASELINES_DIR=$ROOT/build_deps
mkdir -p results/e5
python relax/e5_baselines.py --data data/cp4im/$ds.dat --method $me --timeout 1800 \
  --out results/e5/${ds}_${me}.jsonl
