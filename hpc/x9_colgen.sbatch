#!/bin/bash
# X9: column-generation LP lower bound (0-1 loss), CL, 13 CP4IM x K in {3,5,10}; tasks 0-38
# aggregated negative rows, 39-77 disaggregated (stronger).
#   sbatch --array=0-77 hpc/x9_colgen.sbatch
#SBATCH --job-name=x9_colgen
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
i=$SLURM_ARRAY_TASK_ID
flag=""
if [ $i -ge 39 ]; then flag="--disagg"; i=$((i - 39)); fi
python relax/x9_colgen.py --index $i --out results/x9 --time-limit 14400 --price-limit 900 $flag
