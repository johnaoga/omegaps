#!/usr/bin/env bash
# Reproduce Table 1 from Aoga et al. — 10-fold stratified CV on 13 CP4IM datasets.
#
# Prerequisites:
#   - cargo build --release            (add --features mip and set WITH_MIP=1 for MIP rows)
#   - CP4IM datasets in experiments/datasets/<name>.dat
#     (0/1 matrix, last column = class label; see examples/data/d1.dat)
#
# Usage:
#   ./experiments/run_table1.sh
#   WITH_MIP=1 TIME_LIMIT=3600 ./experiments/run_table1.sh
#
# Output: experiments/results/table1_<dataset>_<problem>_<solver>[_soft].json
#         and a summary in experiments/results/table1.csv

set -euo pipefail

BINARY="./target/release/omegaps"
DATASETS_DIR="experiments/datasets"
RESULTS_DIR="experiments/results"
K=5                       # number of patterns
FOLDS=10                  # stratified CV; seed fixed at 42 in the binary
TIME_LIMIT="${TIME_LIMIT:-3600}"
WITH_MIP="${WITH_MIP:-0}"

mkdir -p "$RESULTS_DIR"

DATASETS=(
    audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo
)

# Experiment identifiers (paper notation): G4CL, G4RL, G4PDT, MIP4<P>±α
RUNS=("greedy cl" "greedy rl" "greedy pdt")
if [[ "$WITH_MIP" == "1" ]]; then
    for p in cl rl pdt cc; do
        RUNS+=("mip $p" "mip $p --soft")
    done
    RUNS+=("mip bmf")
fi

echo "Dataset,Problem,Solver,Soft,k,TrainError,MeanTestError,StdTestError,MeanTimeMs" > "$RESULTS_DIR/table1.csv"

for ds in "${DATASETS[@]}"; do
    DAT="$DATASETS_DIR/${ds}.dat"
    if [[ ! -f "$DAT" ]]; then
        echo "WARNING: $DAT not found — skipping $ds"
        continue
    fi

    for run in "${RUNS[@]}"; do
        read -r solver problem soft <<< "$run"
        suffix=""; [[ -n "${soft:-}" ]] && suffix="_soft"
        out="$RESULTS_DIR/table1_${ds}_${problem}_${solver}${suffix}.json"
        cv=(--cv-folds "$FOLDS")
        [[ "$problem" == "bmf" ]] && cv=()     # BMF has no train/test split
        args=(--labels)                       # CP4IM files carry a label column
        echo -n "Running ${problem}${suffix} k=$K on $ds ($solver) ... "
        if ! result=$("$BINARY" run "$problem" --data "$DAT" --k "$K" --solver "$solver" \
                --time-limit "$TIME_LIMIT" "${args[@]}" "${cv[@]}" ${soft:-} --output "$out" 2>&1); then
            echo "FAILED"; echo "$result" | sed 's/^/    /'
            continue
        fi
        train_err=$(echo "$result" | grep "^error:" | awk '{print $2}')
        mean_err=$(echo "$result" | grep "^mean_error:" | awk '{print $2}')
        std_err=$(echo "$result" | grep "^std_error:" | awk '{print $2}')
        mean_time=$(echo "$result" | grep "^mean_time:" | awk '{print $2}')
        echo "$ds,$problem,$solver,${soft:+yes},$K,$train_err,$mean_err,$std_err,$mean_time" >> "$RESULTS_DIR/table1.csv"
        echo "done (train error=$train_err, mean test error=${mean_err:-n/a})"
    done
done

echo ""
echo "Results written to $RESULTS_DIR/table1.csv"
python3 experiments/analysis/print_table.py "$RESULTS_DIR/table1.csv"
