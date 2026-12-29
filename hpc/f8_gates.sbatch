#!/bin/bash
# F8: example-driven walk on alpha-gates, and DNF search over gates with tightening (omegaps-ls --gate-walk, --gate-space).
#   sbatch --array=0-239 --export=ALL,PART=gates   hpc/f8_gates.sbatch   # ten planted gates, 2 methods, 5 x 12 s
#   sbatch --array=0-259 --export=ALL,PART=alpha   hpc/f8_gates.sbatch   # 26 alpha circuits x 10 seeds, 2 methods, 150 s
#   sbatch --array=0-239 --export=ALL,PART=planted hpc/f8_gates.sbatch   # the F2 DNF instances, 3 methods, 5 x 12 s
#   sbatch --array=0-389 --export=ALL,PART=real    hpc/f8_gates.sbatch   # 39 itemset circuits x 10 seeds, 3 methods, 150 s
#   python relax/f8_gates.py summary
# At most about 90 CPU hours in all (gates 8, alpha 22, planted 12, real 49).
#SBATCH --job-name=f8_gates
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
python relax/f8_gates.py "$PART" --index $SLURM_ARRAY_TASK_ID --out results/f8
