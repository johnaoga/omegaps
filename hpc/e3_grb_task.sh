#!/bin/bash
# One E3 Gurobi task (array index $1 as in e3_hybrid.sbatch): the E3 gradient model as MIP start.
set -euo pipefail
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
CIRCUITS=("cl" "rl" "pdt" "cl --soft" "rl --soft")
i=$1; tl=${2:-1200}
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
python relax/run_grb.py --data "data/cp4im/$ds.dat" --task "$task" $kk ${soft:-} --threads "$GRB_THREADS" \
  --time-limit "$tl" --warm-start "$model" --log "$out/warm.grb.log" --out "$out/warm.json"
