#!/bin/bash
# E2 reference optima: cold MIP (HiGHS), 1 h limit as in CP 2019, full training data.
# 13 datasets x 5 circuits {cl, rl, pdt, cl --soft, rl --soft} = 65 array tasks.
# Each writes its JSON report (with on_params) and the HiGHS log (bound trajectory for E3).
#SBATCH --job-name=e2_mip
#SBATCH --array=0-64
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:30:00   # HiGHS can overrun its 1 h limit on mush/krkp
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
k=5; [ "$task" = "pdt" ] && k=3          # depth-2 tree (3 tests), as in E1
tag="${ds}_${task}${soft:+_soft}"
mkdir -p results/e2
$OMEGAPS run "$task" --data "data/cp4im/$ds.dat" --k "$k" ${soft:-} --solver mip \
  --time-limit 3600 --threads "$SLURM_CPUS_PER_TASK" \
  --mip-log "results/e2/${tag}.highs.log" --output "results/e2/${tag}.json"
