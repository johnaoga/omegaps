#!/bin/bash
# E11: is the relaxation needed? Same rounding + local search from gradient (10/100/1000 epochs), the prototype init and random models.
#SBATCH --job-name=e11_ablation
#SBATCH --array=0-127
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
mkdir -p results/e11
python relax/e11_ablation.py --data-dir data/cp4im --shard $SLURM_ARRAY_TASK_ID --nshards 128 --out results/e11/e11_${SLURM_ARRAY_TASK_ID}.jsonl
