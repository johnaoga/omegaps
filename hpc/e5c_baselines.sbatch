#!/bin/bash
# E5c: DiBRL (our reimplementation from the PAKDD 2026 paper, no public code; 32+32 and 8+8 logic
# units). RuleNaps (rulenaps-car in e5_baselines.py) is not run: it found no rule with the label on
# CP4IM, dense or sparse, and the published code recovers none of the planted rules on the authors'
# own synthetic data here (relax/analysis/rulenaps_sanity.py).
#SBATCH --job-name=e5c_baselines
#SBATCH --array=0-25
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
METHODS=(dibrl dibrl8)
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 2))]}; me=${METHODS[$((i % 2))]}
export BASELINES_DIR=$ROOT/build_deps
mkdir -p results/e5
python relax/e5_baselines.py --data data/cp4im/$ds.dat --method $me --timeout 1800 \
  --out results/e5/${ds}_${me}.jsonl
