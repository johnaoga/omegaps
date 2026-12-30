#!/bin/bash
# E6b: DL8.5 over mined itemsets (2-3 items) and over gradient-learned itemsets (hybrid), CV split.
#SBATCH --job-name=e6b_dl85
#SBATCH --array=0-51
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
METHODS=(dl85-d2-mined3 dl85-d2-grad dl85-d3-grad dl85-d2-grad-pairs)
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 4))]}; me=${METHODS[$((i % 4))]}
mkdir -p results/e6
python relax/e6_trees.py --data data/cp4im/$ds.dat --method $me --out results/e6/${ds}_${me}.jsonl
