#!/bin/bash
# Submit E6d: the circuit array, then per dataset the 11 tree groups after that dataset's circuits
# (and after any extra job ids given as arguments, e.g. a still running E6c task). Run from the repo root
# in a login shell; pass -p <partition> via SBATCH_PARTITION if needed.
set -euo pipefail
DATASETS=(audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo)
extra=${1:-}
circ=$(sbatch --parsable hpc/e6d_circ.sbatch)
echo "circ $circ"
for i in "${!DATASETS[@]}"; do
  dep="afterok:${circ}_$i"
  [ -n "$extra" ] && dep="$dep,afterany:$extra"
  j=$(DS=${DATASETS[$i]} sbatch --parsable --export=ALL --dependency=$dep hpc/e6d_trees.sbatch)
  echo "${DATASETS[$i]} trees $j"
done
