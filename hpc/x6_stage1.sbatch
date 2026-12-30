#!/bin/bash
# X6 stage 1, one task per new dataset (data/x6): E6c gradient itemsets + items/grad/ig3-topG trees,
# then the E6d circuits and the m-of-n trees (E6d group g2); E14 runs separately (hpc/x6_e14.sbatch).
#   sbatch --array=0-23 hpc/x6_stage1.sbatch
#SBATCH --job-name=x6_stage1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=($(ls data/x6/*.dat | xargs -n1 basename | sed 's/\.dat$//' | sort))
ds=${DATASETS[$SLURM_ARRAY_TASK_ID]}
mkdir -p results/x6/e6c results/x6/e6d
python relax/e6c_controls.py --data data/x6/$ds.dat --configs items,grad,ig3-topG \
  --out results/x6/e6c/$ds.jsonl --sets results/x6/e6c/${ds}_sets.jsonl
python relax/e6d_positioning.py circ --data data/x6/$ds.dat --out results/x6/e6d/${ds}_circ.jsonl
python relax/e6d_positioning.py trees --data data/x6/$ds.dat --configs g2 --sets results/x6/e6c/${ds}_sets.jsonl \
  --circ results/x6/e6d/${ds}_circ.jsonl --out results/x6/e6d/${ds}_g2.jsonl
