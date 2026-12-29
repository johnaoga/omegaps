#!/bin/bash
# F9: BoolXAI (Rosenberg et al. 2023) as a baseline. Needs boolxai in the venv:
#   .venv/bin/pip install --no-deps boolxai==1.0.0     (its numpy/scikit-learn pins predate Python 3.12)
#   sbatch --array=0-369 --export=ALL,PART=cv  hpc/f9_boolxai.sbatch   # F7 protocol, 37 datasets x 10 folds, ~6 min each
#   sbatch --array=0-369 --export=ALL,PART=lim hpc/f9_boolxai.sbatch   # literal limits 7/15/31, as F7 trees, ~8 min each
#   sbatch --array=0-298 --export=ALL,PART=opt hpc/f9_boolxai.sbatch   # 13 CP4IM x 10 seeds x 2 languages, 150 s; + 39 x 1,500 s
#   python relax/analysis/f9_summary.py --results results/f9 --f7 results/f7 --f8 results/f8
#SBATCH --job-name=f9_boolxai
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
export OMEGAPS_REQUIRE_FRAMES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python relax/f9_boolxai.py "$PART" --index $SLURM_ARRAY_TASK_ID --out results/f9
