#!/bin/bash
# Audit A3 reruns with fold-wise binarisation (train-only encoder, data/x6frames) on the 18 X6
# datasets whose items change (the 6 purely nominal ones -- monks1-3, car, balance, spect -- get
# the same items on every fold and keep their results).
#   MODE=x6stage1 : --array=0-17      (one dataset each, as hpc/x6_stage1.sbatch)
#   MODE=x6e14    : --array=0-47      (shards of E14 over the 18 datasets)
#   MODE=f7circ   : --array=0-719     (position in hpc/audit_fe_lists/f7circ.txt)
#   MODE=f7trees  : --array=0-179
#   MODE=f4       : --array=0-139     (X8 thresh part at equal time, as F4)
#SBATCH --job-name=audit_fe
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
source hpc/env.sh
export OMEGAPS_REQUIRE_FRAMES=1
DS=(credit-g pima heart-statlog ionosphere sonar breast-w wdbc spambase banknote blood ilpd phoneme kc1 pc1 qsar haberman churn climate)
i=$SLURM_ARRAY_TASK_ID
pick() { sed -n "$((i + 1))p" hpc/audit_fe_lists/$1.txt; }
case "$MODE" in
  x6stage1)
    ds=${DS[$i]}; R=results/x6fe; mkdir -p $R/e6c $R/e6d
    python relax/e6c_controls.py --data data/x6/$ds.dat --configs items,grad,ig3-topG \
      --out $R/e6c/$ds.jsonl --sets $R/e6c/${ds}_sets.jsonl
    python relax/e6d_positioning.py circ --data data/x6/$ds.dat --out $R/e6d/${ds}_circ.jsonl
    python relax/e6d_positioning.py trees --data data/x6/$ds.dat --configs g2 --sets $R/e6c/${ds}_sets.jsonl \
      --circ $R/e6d/${ds}_circ.jsonl --out $R/e6d/${ds}_g2.jsonl ;;
  x6e14)
    mkdir -p results/x6fe/e14
    python relax/e14_alpha.py --data-dir data/x6 --datasets $(IFS=,; echo "${DS[*]}") --seeds 5 --shard $i \
      --nshards 48 --out results/x6fe/e14/e14_$i.jsonl ;;
  f7circ)  python relax/f7_size.py circ  --index $(pick f7circ)  --out results/f7fe ;;
  f7trees) python relax/f7_size.py trees --index $(pick f7trees) --out results/f7fe ;;
  f4)      python relax/x8_breadth.py --equal-time --index $(pick f4) --out results/f4fe ;;
esac
