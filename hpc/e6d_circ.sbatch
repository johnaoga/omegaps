#!/bin/bash
# E6d stage 1: k = 5 cl / rl circuits (itemset and alpha-gate, 5 seeds) per fold, one task per dataset.
#SBATCH --job-name=e6d_circ
#SBATCH --array=0-12
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
ds=${DATASETS[$SLURM_ARRAY_TASK_ID]}
python relax/e6d_positioning.py circ --data data/cp4im/$ds.dat --out results/e6d/${ds}_circ.jsonl
