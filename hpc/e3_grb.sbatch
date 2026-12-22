#!/bin/bash
# E3 with Gurobi: the gradient model of E3 (results/e3/<tag>/model.json; recomputed if absent)
# as MIP start, 1 h; and local branching (Hamming radius 20, 10 min) then a warm MIP (50 min).
# Reference: the cold Gurobi run of e2_grb.sbatch (same array index).
#SBATCH --job-name=e3_grb
#SBATCH --array=0-64
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
CIRCUITS=("cl" "rl" "pdt" "cl --soft" "rl --soft")
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 5))]}
read -r task soft <<< "${CIRCUITS[$((i % 5))]}"
k=5; depth=""; [ "$task" = "pdt" ] && { k=3; depth="--depth 2"; }
tag="${ds}_${task}${soft:+_soft}"
out=results/e3_grb/$tag; mkdir -p "$out"
model=results/e3/$tag/model.json
if [ ! -s "$model" ]; then
  best=""; bestloss=1e9
  for seed in 0 1 2 3 4; do
    python relax/run_relax.py --data "data/cp4im/$ds.dat" --task "$task" --k "$k" $depth ${soft:-} \
      --method exact --seed "$seed" --epochs 1500 --param logit --lr 0.1 \
      --out "$out/relax_s$seed.json" --model-out "$out/model_s$seed.json" --threads 1
    loss=$(python -c "import json;print(json.load(open('$out/relax_s$seed.json'))['polished_loss'])")
    if python -c "import sys;sys.exit(0 if $loss < $bestloss else 1)"; then best=$seed; bestloss=$loss; fi
  done
  cp "$out/model_s$best.json" "$out/model.json"; model=$out/model.json
fi
kk="--k $k"; [ "$task" = "pdt" ] && kk="--depth 2"
python relax/run_grb.py --data "data/cp4im/$ds.dat" --task "$task" $kk ${soft:-} --threads "$SLURM_CPUS_PER_TASK" \
  --time-limit 3600 --warm-start "$model" --log "$out/warm.grb.log" --out "$out/warm.json"
python relax/run_grb.py --data "data/cp4im/$ds.dat" --task "$task" $kk ${soft:-} --threads "$SLURM_CPUS_PER_TASK" \
  --time-limit 600 --warm-start "$model" --hamming 20 --log "$out/lb1.grb.log" --out "$out/lb1.json" \
  --model-out "$out/lb1.model.json"
python relax/run_grb.py --data "data/cp4im/$ds.dat" --task "$task" $kk ${soft:-} --threads "$SLURM_CPUS_PER_TASK" \
  --time-limit 3000 --warm-start "$out/lb1.model.json" --log "$out/lb2.grb.log" --out "$out/lb2.json"
