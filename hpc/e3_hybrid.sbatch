#!/bin/bash
# E3 hybrid: gradient model -> MIP warm start, with and without a local-branching phase.
# Same 65 instances as e2_mip.sbatch (same array index), so the cold-MIP log of E2 is the
# reference. Per instance:
#   1. relax: best of 5 seeds (exact relaxation, T1 rounding, polish) -> model.json
#   2. warm : MIP warm-started from model.json, 1 h                     -> warm.json + log
#   3. lb   : MIP restricted to Hamming radius 20 around model.json, 10 min, then
#             MIP warm-started from that result for the remaining 50 min -> lb2.json + logs
# A HiGHS crash in one stage (seen once: free(): invalid pointer) does not stop the later stages.
# Compare: primal integral and time-to-target from the HiGHS logs, final gap, #proved optimal.
#SBATCH --job-name=e3_hybrid
#SBATCH --array=0-64
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x_%A_%a.out
# #SBATCH --account=<your-account>
# #SBATCH --partition=<cpu-partition>
set -euo pipefail
source hpc/env.sh
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
CIRCUITS=("cl" "rl" "pdt" "cl --soft" "rl --soft")
i=$SLURM_ARRAY_TASK_ID
ds=${DATASETS[$((i / 5))]}
read -r task soft <<< "${CIRCUITS[$((i % 5))]}"
k=5; depth=""; [ "$task" = "pdt" ] && { k=3; depth="--depth 2"; }
tag="${ds}_${task}${soft:+_soft}"
out=results/e3/$tag; mkdir -p "$out"

best=""; bestloss=1e9
[ -s "$out/model.json" ] && SEEDS="" || SEEDS="0 1 2 3 4"   # resubmission: keep the model
for seed in $SEEDS; do
  python relax/run_relax.py --data "data/cp4im/$ds.dat" --task "$task" --k "$k" $depth ${soft:-} \
    --method exact --seed "$seed" --epochs 1500 --param logit --lr 0.1 \
    --out "$out/relax_s$seed.json" --model-out "$out/model_s$seed.json" --threads 1
  loss=$(python -c "import json;print(json.load(open('$out/relax_s$seed.json'))['polished_loss'])")
  if python -c "import sys;sys.exit(0 if $loss < $bestloss else 1)"; then best=$seed; bestloss=$loss; fi
done
[ -n "$best" ] && cp "$out/model_s$best.json" "$out/model.json"
# sanity: omegaps must agree with the Python error of the exported model
$OMEGAPS eval "$task" --data "data/cp4im/$ds.dat" --k "$k" ${soft:-} --params "$out/model.json" > "$out/eval.json"

$OMEGAPS run "$task" --data "data/cp4im/$ds.dat" --k "$k" ${soft:-} --solver mip --threads "$SLURM_CPUS_PER_TASK" \
  --time-limit 3600 --warm-start "$out/model.json" --mip-log "$out/warm.highs.log" --output "$out/warm.json" || echo "warm MIP crashed"

$OMEGAPS run "$task" --data "data/cp4im/$ds.dat" --k "$k" ${soft:-} --solver mip --threads "$SLURM_CPUS_PER_TASK" \
  --time-limit 600 --warm-start "$out/model.json" --local-branching 20 \
  --mip-log "$out/lb1.highs.log" --output "$out/lb1.json" || echo "lb1 MIP crashed"
$OMEGAPS run "$task" --data "data/cp4im/$ds.dat" --k "$k" ${soft:-} --solver mip --threads "$SLURM_CPUS_PER_TASK" \
  --time-limit 3000 --warm-start "$out/lb1.json" --mip-log "$out/lb2.highs.log" --output "$out/lb2.json" || echo "lb2 MIP crashed"
