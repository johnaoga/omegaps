#!/bin/bash
# E13: polish_plus + iterated local search, gradient vs random start, 150 s per run in total.
#SBATCH --job-name=e13_ils
#SBATCH --array=0-129
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
mkdir -p results/e13
python relax/e13_ils.py --data-dir data/cp4im --budget 150 --shard $SLURM_ARRAY_TASK_ID --nshards 130 --out results/e13/e13_${SLURM_ARRAY_TASK_ID}.jsonl
