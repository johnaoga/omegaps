#!/bin/bash
# E4 theory: best k-term DNF found on the exact uniform distribution (full cube {0,1}^n) for every
# (n, m) of E4 (30 pairs), k in {1, 2, 5, 10, 20}; compared with the lower bound of Proposition 2.
#SBATCH --job-name=e4t_theory
#SBATCH --array=0-29
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
mkdir -p results/e4t
rm -f results/e4t/ub_${SLURM_ARRAY_TASK_ID}.jsonl
python relax/analysis/e4_theory.py ub --index $SLURM_ARRAY_TASK_ID --seeds 3 --ils 30 --out results/e4t/ub_${SLURM_ARRAY_TASK_ID}.jsonl
