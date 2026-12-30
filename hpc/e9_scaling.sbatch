#!/bin/bash
# E9 scaling: 18 axis points x {cl, rl} x 3 seeds = 108 tasks (see relax/e9_scaling.py).
#SBATCH --job-name=e9_scaling
#SBATCH --array=0-107
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
python relax/e9_scaling.py --index $SLURM_ARRAY_TASK_ID --omegaps $OMEGAPS --mip-time 600 --greedy-time 3600
