#!/bin/bash
# E2 with Gurobi: cold MIP, 1 h, 4 threads, on the same 65 circuits as e2_mip.sbatch (HiGHS).
# Gurobi's dual bound tells how far the gradient solutions are from optimal.
#SBATCH --job-name=e2_grb
#SBATCH --array=0-64
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:20:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
CIRCUITS=("cl" "rl" "pdt" "cl --soft" "rl --soft")
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 5))]}
read -r task soft <<< "${CIRCUITS[$((i % 5))]}"
k="--k 5"; [ "$task" = "pdt" ] && k="--depth 2"
tag="${ds}_${task}${soft:+_soft}"
mkdir -p results/e2_grb
python relax/run_grb.py --data "data/cp4im/$ds.dat" --task "$task" $k ${soft:-} \
  --time-limit 3600 --threads "$SLURM_CPUS_PER_TASK" \
  --log "results/e2_grb/${tag}.grb.log" --out "results/e2_grb/${tag}.json" \
  --model-out "results/e2_grb/${tag}.model.json"
