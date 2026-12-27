#!/bin/bash
# X8: CNF rules, scoring systems, learned thresholds (400 jobs = part x dataset x fold).
#   sbatch --array=0-399 hpc/x8_breadth.sbatch
#SBATCH --job-name=x8_breadth
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
export SCIKIT_LEARN_DATA=/globalscratch/ucl/inma/jaoga/sklearn_data
python -W ignore relax/x8_breadth.py --index $SLURM_ARRAY_TASK_ID --out results/x8
