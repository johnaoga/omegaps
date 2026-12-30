#!/bin/bash
# F12: Dash et al. (2018) column generation as a heuristic under F10's literal limits, and our search at k = L.
#   sbatch --array=0-77  --export=ALL,PART=run  hpc/f12_brcg.sbatch   # BRCG, 13 CP4IM x 6 limits, 150 s
#   sbatch --array=0-779 --export=ALL,PART=ours hpc/f12_brcg.sbatch   # ours, k = L, 10 seeds, 150 s
#   sbatch --array=0-779 --export=ALL,PART=kbest hpc/f12_brcg.sbatch  # ours, best of k in {2,3,5,8,10} in 150 s
#   python relax/f12_brcg.py summary --f10 results/f10
#SBATCH --job-name=f12_brcg
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
python relax/f12_brcg.py "$PART" --index $SLURM_ARRAY_TASK_ID --out results/f12
