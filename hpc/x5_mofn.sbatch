#!/bin/bash
# X5: E4 rerun with local search. MODE=planted (array 0-89) or MODE=cube (array 0-29).
#   sbatch --array=0-89 --export=ALL,MODE=planted hpc/x5_mofn.sbatch
#   sbatch --array=0-29 --export=ALL,MODE=cube hpc/x5_mofn.sbatch
#SBATCH --job-name=x5_mofn
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/x5_mofn.py "$MODE" --index $SLURM_ARRAY_TASK_ID --out results/x5
