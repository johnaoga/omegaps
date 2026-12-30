#!/bin/bash
# F13: our CL itemset search from the empty model at k = L under --max-total L (F12's setting), two arms
# (ils, hybrid) x 150 s; the improvement trace gives the error at 2 s, 20 s and at BRCG's own time.
#   sbatch --array=0-779 hpc/f13_empty.sbatch
#   python relax/f13_empty.py summary --f10 results/f10 --f12 results/f12
#SBATCH --job-name=f13_empty
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f13_empty.py run --index $SLURM_ARRAY_TASK_ID --out results/f13
