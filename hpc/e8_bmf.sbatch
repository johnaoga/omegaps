#!/bin/bash
# E8 BMF on the 13 CP4IM item matrices, k in {2, 5, 10}: gradient (5 seeds) + ASSO,
# omegaps greedy (1 h), omegaps HiGHS (1 h), Gurobi cold and warm-started (1 h each, n*d*k <= 3e6).
#SBATCH --job-name=e8_bmf
#SBATCH --array=0-38
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 3))]}; KS=(2 5 10); k=${KS[$((i % 3))]}
tag=${ds}_k${k}; out=results/e8; mkdir -p $out
rm -f $out/${tag}_grad.jsonl
python relax/e8_bmf.py --data data/cp4im/$ds.dat --k $k --seeds 5 --out $out/${tag}_grad.jsonl --model-out $out/${tag}_best.json
timeout 4000 $OMEGAPS run bmf --data data/cp4im/$ds.dat --labels --k $k --solver greedy --time-limit 3600 \
  --output $out/${tag}_greedy.json > /dev/null || echo "greedy failed"
cells=$(python -c "import numpy as np;X=np.loadtxt('data/cp4im/$ds.dat')[:,:-1];print(X.size*$k)")
if [ "$cells" -le 3000000 ]; then
  timeout 4000 $OMEGAPS run bmf --data data/cp4im/$ds.dat --labels --k $k --solver mip --time-limit 3600 --threads 4 \
    --output $out/${tag}_highs.json > /dev/null || echo "highs failed"
  python relax/run_grb.py --data data/cp4im/$ds.dat --task bmf --k $k --time-limit 3600 --threads 4 --out $out/${tag}_grb.json || true
  python relax/run_grb.py --data data/cp4im/$ds.dat --task bmf --k $k --time-limit 3600 --threads 4 \
    --warm-start $out/${tag}_best.json --out $out/${tag}_grbwarm.json || true
fi
