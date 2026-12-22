### E5: Friedman / Nemenyi over 13 datasets, 24 methods

Friedman chi2 = 43.9, p = 0.0053. Nemenyi critical difference (alpha = 0.05): CD = 10.09 ranks.

| method | avg_rank | mean_acc | within_CD_of_best |
| --- | --- | --- | --- |
| dibrl | 7.12 | 91.07 | True |
| grad-hybrid-rl | 9.42 | 89.01 | True |
| grad-wthresh-rl | 9.42 | 88.98 | True |
| cart5 | 9.58 | 89.71 | True |
| ripper | 9.88 | 90.51 | True |
| brs | 10.04 | 89.98 | True |
| dibrl8 | 10.27 | 87.38 | True |
| grad-exact-rl | 10.38 | 89.06 | True |
| grad-exact-cl-soft | 10.77 | 89.34 | True |
| grad-hybrid-cl | 11.08 | 88.38 | True |
| grad-exact-cl | 11.38 | 88.46 | True |
| grad-wthresh-cl | 12.69 | 87.80 | True |
| grad-exact-rl-soft | 13.08 | 88.50 | True |
| rlnet10 | 13.15 | 88.37 | True |
| drnet | 13.81 | 86.64 | True |
| omegaps-greedy-rl | 13.88 | 86.57 | True |
| loh64 | 14.35 | 85.85 | True |
| corels | 14.69 | 86.89 | True |
| cart3 | 15.04 | 87.39 | True |
| checklist | 15.27 | 87.00 | True |
| omegaps-greedy-cl | 15.35 | 86.05 | True |
| loh5 | 16.35 | 84.80 | True |
| greedyrl | 16.46 | 84.10 | True |
| rlnet5 | 16.54 | 86.47 | True |

Wilcoxon signed-rank over datasets, gradient variant against each baseline (mean_diff in accuracy points; p_holm: Holm-corrected per gradient variant):

| gradient | baseline | mean_diff | wins | ties | losses | p | p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grad-exact-cl-soft | ripper | -1.174 | 5 | 0 | 8 | 0.376 | 1.000 |
| grad-exact-cl-soft | brs | -0.639 | 6 | 1 | 6 | 0.919 | 1.000 |
| grad-exact-cl-soft | cart5 | -0.370 | 5 | 0 | 8 | 0.542 | 1.000 |
| grad-exact-cl-soft | cart3 | 1.948 | 8 | 0 | 5 | 0.110 | 0.879 |
| grad-exact-cl-soft | corels | 2.449 | 9 | 0 | 4 | 0.057 | 0.688 |
| grad-exact-cl-soft | drnet | 2.704 | 7 | 1 | 5 | 0.322 | 1.000 |
| grad-exact-cl-soft | rlnet10 | 0.968 | 9 | 0 | 4 | 0.068 | 0.749 |
| grad-exact-cl-soft | rlnet5 | 2.873 | 10 | 0 | 3 | 0.033 | 0.458 |
| grad-exact-cl-soft | greedyrl | 5.244 | 11 | 0 | 2 | 0.005 | 0.074 |
| grad-exact-cl-soft | omegaps-greedy-rl | 2.769 | 9 | 0 | 4 | 0.080 | 0.749 |
| grad-exact-cl-soft | omegaps-greedy-cl | 3.293 | 9 | 0 | 4 | 0.068 | 0.749 |
| grad-exact-cl-soft | checklist | 2.340 | 10 | 0 | 3 | 0.048 | 0.622 |
| grad-exact-cl-soft | loh5 | 4.542 | 9 | 2 | 2 | 0.023 | 0.352 |
| grad-exact-cl-soft | loh64 | 3.494 | 6 | 1 | 6 | 0.519 | 1.000 |
| grad-exact-cl-soft | dibrl | -1.733 | 4 | 1 | 8 | 0.179 | 1.000 |
| grad-exact-cl-soft | dibrl8 | 1.963 | 6 | 2 | 5 | 0.519 | 1.000 |
| grad-exact-rl | ripper | -1.455 | 6 | 1 | 6 | 0.611 | 1.000 |
| grad-exact-rl | brs | -0.921 | 4 | 0 | 9 | 0.635 | 1.000 |
| grad-exact-rl | cart5 | -0.651 | 5 | 0 | 8 | 0.273 | 1.000 |
| grad-exact-rl | cart3 | 1.667 | 9 | 0 | 4 | 0.110 | 0.989 |
| grad-exact-rl | corels | 2.168 | 10 | 0 | 3 | 0.127 | 1.000 |
| grad-exact-rl | drnet | 2.423 | 7 | 0 | 6 | 0.094 | 0.942 |
| grad-exact-rl | rlnet10 | 0.687 | 9 | 0 | 4 | 0.216 | 1.000 |
| grad-exact-rl | rlnet5 | 2.592 | 10 | 0 | 3 | 0.008 | 0.129 |
| grad-exact-rl | greedyrl | 4.963 | 10 | 0 | 3 | 0.008 | 0.129 |
| grad-exact-rl | omegaps-greedy-rl | 2.488 | 9 | 0 | 4 | 0.146 | 1.000 |
| grad-exact-rl | omegaps-greedy-cl | 3.012 | 10 | 0 | 3 | 0.048 | 0.574 |
| grad-exact-rl | checklist | 2.059 | 9 | 2 | 2 | 0.029 | 0.381 |
| grad-exact-rl | loh5 | 4.261 | 10 | 1 | 2 | 0.024 | 0.335 |
| grad-exact-rl | loh64 | 3.213 | 9 | 1 | 3 | 0.062 | 0.688 |
| grad-exact-rl | dibrl | -2.014 | 4 | 0 | 9 | 0.168 | 1.000 |
| grad-exact-rl | dibrl8 | 1.682 | 4 | 1 | 8 | 0.973 | 1.000 |
| grad-hybrid-rl | ripper | -1.505 | 7 | 0 | 6 | 0.750 | 1.000 |
| grad-hybrid-rl | brs | -0.970 | 7 | 0 | 6 | 0.946 | 1.000 |
| grad-hybrid-rl | cart5 | -0.701 | 8 | 0 | 5 | 0.946 | 1.000 |
| grad-hybrid-rl | cart3 | 1.617 | 9 | 0 | 4 | 0.127 | 0.942 |
| grad-hybrid-rl | corels | 2.118 | 10 | 0 | 3 | 0.094 | 0.942 |
| grad-hybrid-rl | drnet | 2.373 | 10 | 0 | 3 | 0.057 | 0.688 |
| grad-hybrid-rl | rlnet10 | 0.637 | 9 | 0 | 4 | 0.340 | 1.000 |
| grad-hybrid-rl | rlnet5 | 2.542 | 11 | 0 | 2 | 0.003 | 0.055 |
| grad-hybrid-rl | greedyrl | 4.913 | 10 | 0 | 3 | 0.017 | 0.256 |
| grad-hybrid-rl | omegaps-greedy-rl | 2.438 | 9 | 0 | 4 | 0.094 | 0.942 |
| grad-hybrid-rl | omegaps-greedy-cl | 2.962 | 11 | 0 | 2 | 0.040 | 0.557 |
| grad-hybrid-rl | checklist | 2.009 | 9 | 0 | 4 | 0.068 | 0.749 |
| grad-hybrid-rl | loh5 | 4.211 | 10 | 1 | 2 | 0.043 | 0.565 |
| grad-hybrid-rl | loh64 | 3.163 | 9 | 2 | 2 | 0.102 | 0.942 |
| grad-hybrid-rl | dibrl | -2.064 | 4 | 0 | 9 | 0.305 | 1.000 |
| grad-hybrid-rl | dibrl8 | 1.632 | 5 | 1 | 7 | 0.761 | 1.000 |
| grad-hybrid-cl | ripper | -2.136 | 7 | 0 | 6 | 0.685 | 1.000 |
| grad-hybrid-cl | brs | -1.602 | 6 | 1 | 6 | 0.919 | 1.000 |
| grad-hybrid-cl | cart5 | -1.332 | 5 | 0 | 8 | 0.497 | 1.000 |
| grad-hybrid-cl | cart3 | 0.986 | 9 | 0 | 4 | 0.340 | 1.000 |
| grad-hybrid-cl | corels | 1.487 | 7 | 1 | 5 | 0.305 | 1.000 |
| grad-hybrid-cl | drnet | 1.742 | 9 | 0 | 4 | 0.168 | 1.000 |
| grad-hybrid-cl | rlnet10 | 0.006 | 7 | 0 | 6 | 0.946 | 1.000 |
| grad-hybrid-cl | rlnet5 | 1.911 | 9 | 0 | 4 | 0.080 | 1.000 |
| grad-hybrid-cl | greedyrl | 4.282 | 9 | 0 | 4 | 0.057 | 0.918 |
| grad-hybrid-cl | omegaps-greedy-rl | 1.807 | 7 | 0 | 6 | 0.273 | 1.000 |
| grad-hybrid-cl | omegaps-greedy-cl | 2.331 | 8 | 0 | 5 | 0.146 | 1.000 |
| grad-hybrid-cl | checklist | 1.378 | 8 | 0 | 5 | 0.094 | 1.000 |
| grad-hybrid-cl | loh5 | 3.580 | 9 | 1 | 3 | 0.087 | 1.000 |
| grad-hybrid-cl | loh64 | 2.532 | 7 | 1 | 5 | 0.322 | 1.000 |
| grad-hybrid-cl | dibrl | -2.695 | 3 | 0 | 10 | 0.094 | 1.000 |
| grad-hybrid-cl | dibrl8 | 1.001 | 5 | 1 | 7 | 1.000 | 1.000 |

Fold-level Wilcoxon (130 dataset x fold pairs; folds of a dataset are not independent):

| gradient | baseline | n | mean_diff | p |
| --- | --- | --- | --- | --- |
| grad-exact-cl-soft | ripper | 130 | -1.174 | 0.078 |
| grad-exact-cl-soft | brs | 130 | -0.639 | 0.314 |
| grad-exact-cl-soft | cart5 | 130 | -0.370 | 0.233 |
| grad-exact-cl-soft | corels | 130 | 2.449 | 0.000 |
| grad-exact-cl-soft | rlnet10 | 130 | 0.968 | 0.111 |
| grad-exact-rl | ripper | 130 | -1.455 | 0.036 |
| grad-exact-rl | brs | 130 | -0.921 | 0.804 |
| grad-exact-rl | cart5 | 130 | -0.651 | 0.264 |
| grad-exact-rl | corels | 130 | 2.168 | 0.000 |
| grad-exact-rl | rlnet10 | 130 | 0.687 | 0.091 |

### E10: exact vs weighted threshold (and the hybrid, E10h)

acc_diff: mean over datasets of (a - b) mean test accuracy (points), Wilcoxon over the 13 datasets; best_of_seeds_diff / p_folds: the model with the lowest training error per fold, 130 paired folds; seed_sd_diff: mean seed standard deviation (a - b), Wilcoxon over datasets.

| task | a | b | n_datasets | acc_diff | p_datasets | wins | losses | best_of_seeds_diff | p_folds | seed_sd_diff | p_seed_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cl | exact | wthresh | 13 | 0.706 | 0.146 | 9 | 4 | 0.767 | 0.484 | -0.297 | 0.497 |
| cl | hybrid | exact | 13 | -0.141 | 0.735 | 6 | 7 | 0.145 | 0.151 | 0.012 | 0.787 |
| cl | hybrid | wthresh | 13 | 0.565 | 0.004 | 10 | 1 | 0.913 | 0.003 | -0.285 | 0.203 |
| rl | exact | wthresh | 13 | 0.102 | 0.919 | 6 | 6 | 0.321 | 0.812 | -0.302 | 0.322 |
| rl | hybrid | exact | 13 | -0.033 | 0.866 | 6 | 6 | -0.168 | 0.564 | 0.269 | 0.357 |
| rl | hybrid | wthresh | 13 | 0.069 | 0.973 | 6 | 6 | 0.153 | 0.206 | -0.033 | 0.973 |

### Size against accuracy

Mean test accuracy and literals (after removing patterns that never act on the training fold; gradient: best of 5 seeds per fold by training error). pareto: no method has fewer literals and higher accuracy.

| method | k | test_acc | n_literals | n_rules | pareto |
| --- | --- | --- | --- | --- | --- |
| grad-exact-cl | 1.00 | 81.75 | 4.36 | 1.00 | True |
| corels |  | 86.89 | 4.45 | 2.32 | True |
| greedyrl |  | 84.10 | 4.46 | 4.46 | False |
| grad-exact-rl | 1.00 | 83.02 | 5.17 | 0.98 | False |
| checklist |  | 87.07 | 8.14 | 1.00 | True |
| grad-exact-rl | 2.00 | 86.60 | 9.91 | 1.85 | False |
| grad-exact-cl | 2.00 | 85.18 | 9.92 | 1.86 | False |
| brs |  | 89.98 | 12.04 | 4.31 | True |
| grad-exact-rl | 3.00 | 87.71 | 13.76 | 2.52 | False |
| grad-exact-cl | 3.00 | 87.49 | 15.13 | 2.67 | False |
| ripper |  | 90.51 | 16.32 | 5.22 | True |
| cart3 |  | 87.39 | 19.14 | 6.71 | False |
| grad-exact-rl | 5.00 | 88.02 | 21.05 | 3.91 | False |
| grad-exact-cl-soft | 1.00 | 87.86 | 21.19 | 1.00 | False |
| grad-exact-cl | 5.00 | 88.34 | 23.20 | 4.08 | False |
| grad-exact-cl-soft | 2.00 | 88.41 | 38.37 | 1.88 | False |
| grad-exact-rl | 10.00 | 88.62 | 39.25 | 6.28 | False |
| grad-exact-cl | 10.00 | 89.37 | 41.44 | 6.68 | False |
| grad-exact-cl-soft | 3.00 | 88.64 | 53.52 | 2.65 | False |
| rlnet5 |  | 86.47 | 59.95 | 5.00 | False |
| grad-exact-cl-soft | 5.00 | 89.56 | 74.09 | 3.81 | False |
| cart5 |  | 89.71 | 77.53 | 17.23 | False |
| grad-exact-cl-soft | 10.00 | 89.56 | 107.36 | 5.66 | False |
| rlnet10 |  | 88.37 | 156.24 | 10.00 | False |
| drnet |  | 86.64 | 584.02 | 39.10 | False |
| dibrl8 |  | 87.38 | 680.23 | 16.00 | False |
| dibrl |  | 91.07 | 2199.16 | 63.92 | True |
