#!/usr/bin/env bash
# Reproduce Figure 5 from Aoga et al. — Hepa sensitivity analysis.
#
# Varies k from 1 to 5 for CL, RL and PDT on the Hepa dataset (10-fold CV),
# with the greedy solver, plus the MIP solver ± soft gates when WITH_MIP=1.
#
# Usage:
#   ./experiments/run_figure5.sh
#   WITH_MIP=1 TIME_LIMIT=3600 ./experiments/run_figure5.sh
#
# Output: experiments/results/figure5_<problem>_<solver>[_soft]_k<k>.json,
#         experiments/results/figure5.csv and experiments/results/figure5.png

set -euo pipefail

BINARY="./target/release/omegaps"
RESULTS_DIR="experiments/results"
HEPA="experiments/datasets/hepa.dat"
FOLDS=10
TIME_LIMIT="${TIME_LIMIT:-3600}"
WITH_MIP="${WITH_MIP:-0}"

mkdir -p "$RESULTS_DIR"

if [[ ! -f "$HEPA" ]]; then
    echo "ERROR: $HEPA not found — download the CP4IM datasets first."
    exit 1
fi

RUNS=("greedy cl" "greedy rl" "greedy pdt")
if [[ "$WITH_MIP" == "1" ]]; then
    for p in cl rl pdt; do
        RUNS+=("mip $p" "mip $p --soft")
    done
fi

echo "k,problem,solver,soft,train_accuracy,test_accuracy,mean_time_ms" > "$RESULTS_DIR/figure5.csv"

for k in $(seq 1 5); do
    for run in "${RUNS[@]}"; do
        read -r solver problem soft <<< "$run"
        suffix=""; [[ -n "${soft:-}" ]] && suffix="_soft"
        out="$RESULTS_DIR/figure5_${problem}_${solver}${suffix}_k${k}.json"
        echo -n "${problem}${suffix} ($solver) k=$k on Hepa ... "
        result=$("$BINARY" run "$problem" --data "$HEPA" --k "$k" --solver "$solver" \
            --time-limit "$TIME_LIMIT" --cv-folds "$FOLDS" ${soft:-} --output "$out" 2>&1)
        train=$(echo "$result" | grep "^mean_train_accuracy:" | awk '{print $2}')
        test=$(echo "$result" | grep "^mean_test_accuracy:" | awk '{print $2}')
        time=$(echo "$result" | grep "^mean_time:" | awk '{print $2}')
        echo "$k,$problem,$solver,${soft:+yes},$train,$test,$time" >> "$RESULTS_DIR/figure5.csv"
        echo "test accuracy=$test"
    done
done

echo ""
echo "Results written to $RESULTS_DIR/figure5.csv"
python3 experiments/analysis/plot_figure5.py "$RESULTS_DIR/figure5.csv" "$RESULTS_DIR/figure5.png"
echo "Plot written to $RESULTS_DIR/figure5.png"
