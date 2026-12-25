#!/bin/bash
# One E8 Gurobi task: BMF of dataset $1 with k = $2, warm-started from the best gradient/ASSO
# model (computed here if results/e8/<tag>_best.json is absent); skipped when n*d*k > 3e6.
set -euo pipefail
ds=$1; k=$2; tl=${3:-900}; tag=${ds}_k${k}; out=results/e8; mkdir -p $out
cells=$(python -c "import numpy as np;X=np.loadtxt('data/cp4im/$ds.dat')[:,:-1];print(X.size*$k)")
if [ "$cells" -gt 3000000 ]; then echo "skip $tag: $cells cells x factors"; exit 0; fi
if [ ! -s $out/${tag}_best.json ]; then
  python relax/e8_bmf.py --data data/cp4im/$ds.dat --k $k --seeds 5 --out $out/${tag}_grbprep.jsonl --model-out $out/${tag}_best.json
fi
python relax/run_grb.py --data data/cp4im/$ds.dat --task bmf --k $k --time-limit $tl --threads $GRB_THREADS \
  --warm-start $out/${tag}_best.json --out $out/${tag}_grbwarm.json
