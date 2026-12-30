#!/bin/bash
# E0: closed forms vs brute force (both Poisson-binomial paths), T1 monotonicity, and the Python
# evaluator against omegaps eval on random models (8 datasets x 8 circuits x 6 models).
#SBATCH --job-name=e0_checks
#SBATCH --array=0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
mkdir -p results/e0
python relax/check_exactness.py | tee results/e0/exactness.txt
rm -f results/e0/crosscheck.jsonl
python relax/e0_crosscheck.py --omegaps "$OMEGAPS" --out results/e0/crosscheck.jsonl | tee results/e0/crosscheck.txt
