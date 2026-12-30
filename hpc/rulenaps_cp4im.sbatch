#!/bin/bash
# RuleNaps rule counts on the 13 CP4IM datasets (dense / sparse x 3 settings); see relax/analysis/rulenaps_cp4im.py
#SBATCH --job-name=rulenaps_cp4im
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
source hpc/env.sh
export BASELINES_DIR=$ROOT/build_deps
mkdir -p results/e5c_rulenaps
python relax/analysis/rulenaps_cp4im.py data/cp4im results/e5c_rulenaps/cp4im.jsonl
