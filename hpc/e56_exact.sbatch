#!/bin/bash
# E5/E6 exact solvers on the omegaps 10-fold CV split: 13 sets x {cl, rl, cl --soft, rl --soft, pdt},
# k = 5 (pdt: 3 tests = depth 2). omegaps greedy (600 s / fold) and HiGHS (300 s / fold, 4 threads).
# The gradient side: sweep.py --grid e10 / e5s and e6_trees.py.
#SBATCH --job-name=e56_exact
#SBATCH --array=0-64
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
CIRCUITS=("cl" "rl" "cl --soft" "rl --soft" "pdt")
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 5))]}
read -r task soft <<< "${CIRCUITS[$((i % 5))]}"
k=5; [ "$task" = "pdt" ] && k=3
tag="${ds}_${task}${soft:+_soft}"
out=results/e56_exact; mkdir -p $out
[ -s $out/${tag}_greedy.json ] || $OMEGAPS run $task --data data/cp4im/$ds.dat --k $k ${soft:-} --solver greedy \
  --time-limit 600 --cv-folds 10 --output $out/${tag}_greedy.json > /dev/null
[ -s $out/${tag}_highs.json ] || $OMEGAPS run $task --data data/cp4im/$ds.dat --k $k ${soft:-} --solver mip \
  --time-limit 300 --threads 4 --cv-folds 10 --output $out/${tag}_highs.json > /dev/null
