#!/bin/bash
# E7b: augmented Lagrangian + feasibility repair, and the E7 Lagrangian + repair (ablation), same settings as E7.
#SBATCH --job-name=e7b_auglag
#SBATCH --array=0-116
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
i=$SLURM_ARRAY_TASK_ID
KS=(2 3 5); FR=(0.05 0.1); desc=""
if [ $i -lt 78 ]; then
  ds=${DATASETS[$((i / 6))]}; r=$((i % 6)); k=${KS[$((r / 2))]}; fr=${FR[$((r % 2))]}; tag=${ds}_k${k}_min${fr}
else
  j=$((i - 78)); ds=${DATASETS[$((j / 3))]}; k=${KS[$((j % 3))]}; fr=0.1; desc="--desc"; tag=${ds}_k${k}_min${fr}_desc
fi
mkdir -p results/e7b
for me in auglag lagrangian+repair; do
  rm -f results/e7b/${tag}_${me}.jsonl
  python relax/e7_cluster.py --data data/cp4im/$ds.dat --k $k --min-frac $fr --seeds 5 $desc --method $me \
    --out results/e7b/${tag}_${me}.jsonl
done
