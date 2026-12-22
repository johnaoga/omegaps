#!/bin/bash
# E7 exactly-one clustering with min cluster size: 13 sets x k in {2,3,5} x min size {5%,10%}.
# Gradient (unconstrained + Lagrangian, 5 seeds) and Gurobi (1 h, 4 threads).
#SBATCH --job-name=e7_cluster
#SBATCH --array=0-77
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 6))]}; r=$((i % 6))
KS=(2 3 5); FR=(0.05 0.1)
k=${KS[$((r / 2))]}; fr=${FR[$((r % 2))]}
tag=${ds}_k${k}_min${fr}
mkdir -p results/e7
rm -f results/e7/${tag}_grad.jsonl
python relax/e7_cluster.py --data data/cp4im/$ds.dat --k $k --min-frac $fr --seeds 5 --out results/e7/${tag}_grad.jsonl
python relax/run_grb.py --data data/cp4im/$ds.dat --task cc --k $k --min-frac $fr --time-limit 3600 --threads 4 \
  --log results/e7/${tag}.grb.log --out results/e7/${tag}_grb.json
