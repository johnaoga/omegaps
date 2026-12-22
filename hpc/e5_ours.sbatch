#!/bin/bash
# E5 our side, exact solvers on the same CV split: 13 sets x {cl, rl, cl --soft, rl --soft}, k = 5.
# omegaps greedy, omegaps HiGHS (300 s / fold) and Gurobi (300 s / fold, 4 threads).
# The gradient side is sweep.py --grid e10 (itemsets) and --grid e5s (alpha-gates).
#SBATCH --job-name=e5_ours
#SBATCH --array=0-51
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
CIRCUITS=("cl" "rl" "cl --soft" "rl --soft")
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 4))]}
read -r task soft <<< "${CIRCUITS[$((i % 4))]}"
tag="${ds}_${task}${soft:+_soft}"
out=results/e5_ours; mkdir -p $out
[ -s $out/${tag}_greedy.json ] || $OMEGAPS run $task --data data/cp4im/$ds.dat --k 5 ${soft:-} --solver greedy \
  --time-limit 600 --cv-folds 10 --output $out/${tag}_greedy.json > /dev/null
[ -s $out/${tag}_highs.json ] || $OMEGAPS run $task --data data/cp4im/$ds.dat --k 5 ${soft:-} --solver mip \
  --time-limit 300 --threads 4 --cv-folds 10 --output $out/${tag}_highs.json > /dev/null
for f in 0 1 2 3 4 5 6 7 8 9; do
  [ -s $out/${tag}_grb_f$f.json ] || python relax/run_grb.py --data data/cp4im/$ds.dat --task $task --k 5 ${soft:-} \
    --cv-folds 10 --fold $f --time-limit 300 --threads 4 --out $out/${tag}_grb_f$f.json
done
