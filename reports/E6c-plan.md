# E6c — controls for the hybrid trees (DL8.5 over gradient itemsets)

E6b found that DL8.5 depth 3 over items + gradient-learned itemsets reaches 89.2% test accuracy, against 88.1% for
DL8.5 depth 3 over items. E6c asks whether that gain needs the *gradient* itemsets, or whether any conjunctive
candidates of the same number would do. Per CV fold it runs DL8.5 depth 3 over the items plus:

| config | extra Boolean features |
| --- | --- |
| `items` | none (= E6 `dl85-d3`, sanity check) |
| `grad` | the E6b gradient itemsets G (≥ 2 items, covering ≥ 1 training row) (= E6b `dl85-d3-grad`) |
| `ig3-topG` | the \|G\| mined 2–3 itemsets with the highest information gain, support ≥ 3% |
| `ig10-topG` | the same at support ≥ 10% (the E6b `mined3` miner cut to \|G\|) |
| `random-G` | \|G\| random itemsets with the same sizes as G, each covering ≥ 1 training row |
| `mined3-all` | all mined 2–3 itemsets at 10%, top 2000 by information gain (E6b's depth-2 control, now at depth 3) |

## Files (copy into the repository, same paths)

- `relax/e6c_controls.py` — the experiment. Uses `e6_trees.grad_itemsets` unchanged; the miner `mine_ig` returns
  the same itemsets as `e6_trees.mined_itemsets` (checked on 40 of 40 folds of ttt, hepa, lymp, vote) but computes
  supports by matrix products, so the 3% threshold stays fast on spli and mush.
- `hpc/e6c_controls.sbatch` — 13 array tasks, one per dataset, 1 core, 16 GB, 24 h limit (expected ≤ 2 h; spli and
  mush are the longest because of the gradient stage). Each task resumes where it stopped.
- `relax/analysis/e6c_summary.py` — tables and paired Wilcoxon tests (`grad` against each control).

## Run

```bash
cd ~/omegaps            # repository root, experiments branch
sbatch hpc/e6c_controls.sbatch
# when the 13 tasks are done:
python relax/analysis/e6c_summary.py results/e6c reports/summary   # writes reports/summary/E6C.md, e6c_folds.csv
```

Then commit `reports/summary/E6C.md`, `reports/summary/e6c_folds.csv` and `results/e6c/*_sets.jsonl` (the
gradient itemsets of every fold, so that trees can be rebuilt without the gradient stage) to the experiments branch.

## Checked here before handing over

- A smoke test on hepa fold 0, with a stand-in exact tree solver in place of pydl85, wrote rows for `items`, `grad`,
  `ig3-topG`, `ig10-topG` and `random-G`; `items` and `grad` reproduce the cluster's E6 training accuracy on that
  fold (93.5% and 98.4%). `mined3-all` was not run here (2,068 features are too many for the stand-in solver);
  on the cluster DL8.5 has a 600 s limit per run and timeouts are flagged in the output.
- The same four datasets were run locally for all configs except `mined3-all` (40 folds); results are in
  `tictactoe-trees.md`.
