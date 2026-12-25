#!/bin/bash
# E6d stage 2: one dataset (DS env var) x one config group per array task (g0..g10, see e6d_positioning.py).
# Submit with hpc/e6d_submit.sh, which makes each dataset wait for its circuits and its E6c itemsets.
#SBATCH --job-name=e6d_trees
#SBATCH --array=0-10
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
g=g$SLURM_ARRAY_TASK_ID
python relax/e6d_positioning.py trees --data data/cp4im/$DS.dat --configs $g --sets results/e6c/${DS}_sets.jsonl \
  --circ results/e6d/${DS}_circ.jsonl --out results/e6d/${DS}_$g.jsonl
