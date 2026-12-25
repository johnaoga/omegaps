#!/bin/bash
# E4 planted m-of-n: n in {6, 10, 14}, every m in 1..n, noise in {0, 0.05, 0.1}, 5 seeds.
# alpha-gates: 3 restarts x 5 portfolio inits = 15 fits; DNFs: 3 restarts.
# One array task per (n, m, noise): 3 noise levels x (6 + 10 + 14) values of (n, m) = 90 tasks.
# m = n is the control (a plain conjunction). min_dnf_terms = C(n, m) is logged per row.
#SBATCH --job-name=e4_planted
#SBATCH --array=0-89
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
# #SBATCH --account=<your-account>
# #SBATCH --partition=<cpu-partition>
set -euo pipefail
source hpc/env.sh
mkdir -p results/e4
CONFIGS=()
for noise in 0 0.05 0.1; do
  for n in 6 10 14; do for m in $(seq 1 "$n"); do CONFIGS+=("$n $m $noise"); done; done
done
read -r n m noise <<< "${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
python relax/e4_planted.py --d 30 --n "$n" --m "$m" --noise "$noise" --seeds 5 --restarts 3 \
  --dnf-k 1,2,5,10,20 --out "results/e4/e4_n${n}_m${m}_noise${noise}.jsonl"
