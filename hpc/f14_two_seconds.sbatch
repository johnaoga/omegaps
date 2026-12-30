#!/bin/bash
# F14: our arms of F12 rerun with 2 s and with BRCG's own time per cell (the time question).
#   sbatch --array=0-779 hpc/f14_two_seconds.sbatch
#   python relax/f14_two_seconds.py summary --f13-runs reports/summary/f13_runs.csv
#SBATCH --job-name=f14_2s
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f14_two_seconds.py run --index $SLURM_ARRAY_TASK_ID --out results/f14 --f12 results/f12
