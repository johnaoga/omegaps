#!/bin/bash
# E9: rerun only the HiGHS part for indices whose MIP overran the e9_scaling wall time or memory.
# Usage: sbatch --array=24-29,73-76,105-107 hpc/e9_mip_rerun.sbatch
#SBATCH --job-name=e9_mip
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/e9_scaling.py --index $SLURM_ARRAY_TASK_ID --omegaps $OMEGAPS --mip-time 600 --mip-only
