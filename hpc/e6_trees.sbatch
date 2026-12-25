#!/bin/bash
# E6 itemset trees vs DL8.5 / CART: 13 sets x 10 methods, omegaps 10-fold CV split.
#SBATCH --job-name=e6_trees
#SBATCH --array=0-129
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
METHODS=(pdt2-grad pdt3-grad pdt2-grb dl85-d2 dl85-d3 dl85-d4 dl85-d2-pairs cart2 cart3 cart4)  # pdt2-grb tasks (i % 10 == 2) not run
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 10))]}; me=${METHODS[$((i % 10))]}
mkdir -p results/e6
python relax/e6_trees.py --data data/cp4im/$ds.dat --method $me --out results/e6/${ds}_${me}.jsonl
