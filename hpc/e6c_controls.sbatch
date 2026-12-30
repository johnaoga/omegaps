#!/bin/bash
# E6c: controls for the E6b hybrid trees. DL8.5 depth 3 over items + {gradient itemsets, the same number of
# information-gain itemsets mined at 3 % and 10 % support, random itemsets of the same sizes, all 2000 mined
# itemsets}, omegaps 10-fold CV split. One task per dataset; it resumes where it stopped.
# Longest expected tasks (from E6b fit times): spli about 1.5 h and mush about 1.2 h for the gradient stage,
# plus up to 10 min per DL8.5 run for mined3-all (time limit 600 s, timeouts are flagged in the output).
#SBATCH --job-name=e6c_controls
#SBATCH --array=0-12
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
ds=${DATASETS[$SLURM_ARRAY_TASK_ID]}
mkdir -p results/e6c
python relax/e6c_controls.py --data data/cp4im/$ds.dat --out results/e6c/$ds.jsonl --sets results/e6c/${ds}_sets.jsonl
