# omegaps-relax experiments: results summary

## Progress — runs found against runs planned

Planned counts follow the sbatch arrays and the Gurobi queue (hpc/make_grb_tasks.py). E8 HiGHS runs only on small matrices (n*d*k <= 3e6); E8 Gurobi skips larger ones. E8 omegaps greedy is stopped after 4000 s: on mush and spli with k = 5, 10 it overruns its own 1 h limit and leaves no model. E9 HiGHS at N = 100k gives no result within 8 h despite its 600 s limit (6 settings).

| experiment   | component                                             |   found |   planned | status   |
|:-------------|:------------------------------------------------------|--------:|----------:|:---------|
| E0           | evaluator cross-check (models)                        |     360 |       360 | complete |
| E1           | relaxation runs                                       |    1950 |      1950 | complete |
| E1           | two-phase hybrid runs                                 |     390 |       390 | complete |
| E2           | gradient runs (4 inits x 10 seeds)                    |    2600 |      2600 | complete |
| E2           | HiGHS cold 1 h                                        |      65 |        65 | complete |
| E2           | Gurobi cold 20 min                                    |      65 |        65 | complete |
| E3           | HiGHS warm 1 h                                        |      65 |        65 | complete |
| E3           | HiGHS local branching (lb1, lb2)                      |      65 |        65 | complete |
| E3           | Gurobi warm 10 min                                    |      65 |        65 | complete |
| E4           | planted m-of-n runs                                   |    2700 |      2700 | complete |
| E5           | baseline ripper (folds)                               |     130 |       130 | complete |
| E5           | baseline corels (folds)                               |     130 |       130 | complete |
| E5           | baseline brs (folds)                                  |     130 |       130 | complete |
| E5           | baseline greedyrl (folds)                             |     130 |       130 | complete |
| E5           | baseline cart3 (folds)                                |     130 |       130 | complete |
| E5           | baseline cart5 (folds)                                |     130 |       130 | complete |
| E5           | baseline drnet (folds)                                |     130 |       130 | complete |
| E5           | baseline rlnet5 (folds)                               |     130 |       130 | complete |
| E5           | baseline rlnet10 (folds)                              |     130 |       130 | complete |
| E5           | gradient alpha-gate CV runs                           |    1300 |      1300 | complete |
| E5/E6        | omegaps greedy + HiGHS CV                             |     130 |       130 | complete |
| E6           | pdt2-grad (folds)                                     |     130 |       130 | complete |
| E6           | pdt3-grad (folds)                                     |     130 |       130 | complete |
| E6           | dl85-d2 (folds)                                       |     130 |       130 | complete |
| E6           | dl85-d3 (folds)                                       |     130 |       130 | complete |
| E6           | dl85-d4 (folds)                                       |     130 |       130 | complete |
| E6           | dl85-d2-pairs (folds)                                 |     130 |       130 | complete |
| E6           | cart2 (folds)                                         |     130 |       130 | complete |
| E6           | cart3 (folds)                                         |     130 |       130 | complete |
| E6           | cart4 (folds)                                         |     130 |       130 | complete |
| E7           | gradient settings                                     |     117 |       117 | complete |
| E7           | Gurobi 15 min                                         |     117 |       117 | complete |
| E8           | gradient + ASSO                                       |      39 |        39 | complete |
| E8           | omegaps greedy                                        |      35 |        39 | partial  |
| E8           | Gurobi warm 15 min                                    |      35 |        39 | partial  |
| E9           | settings (gradient + greedy)                          |     108 |       108 | complete |
| E9           | HiGHS (N <= 100k)                                     |      90 |        96 | partial  |
| E10          | runs (13 x 2 tasks x 2 methods x 10 folds x 10 seeds) |    5200 |      5200 | complete |


## E0 — exactness and evaluator agreement

```
max |closed form - brute force| = 5.77e-15
E0 OK
```

```
360 of 360 models match omegaps
```

| task   | soft   |   models |   match |
|:-------|:-------|---------:|--------:|
| bmf    | False  |       24 |      24 |
| cc     | False  |       48 |      48 |
| cl     | False  |       48 |      48 |
| cl     | True   |       48 |      48 |
| pdt    | False  |       96 |      96 |
| rl     | False  |       48 |      48 |
| rl     | True   |       48 |      48 |


## E1 — rounding gap of each relaxation

1950 runs (0 failed); seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

Mean % training error over runs (k = 5, depth-2 trees, 1000 epochs, prototype init).

| task   | method   |   runs |   relaxed |   own_round |   lost_runs |   max_loss_pts |   t1_round |   polished |
|:-------|:---------|-------:|----------:|------------:|------------:|---------------:|-----------:|-----------:|
| cl     | exact    |    130 |      8.73 |        8.71 |           1 |           0.02 |       8.52 |       8.29 |
| cl     | godel    |    130 |     23.26 |       23.20 |           1 |           0.08 |      15.92 |      13.96 |
| cl     | naive    |    130 |      8.73 |        8.71 |           1 |           0.02 |       8.52 |       8.31 |
| cl     | ste      |    130 |     49.56 |       49.56 |           0 |           0.00 |      15.60 |      12.21 |
| cl     | wthresh  |    130 |     10.50 |       11.04 |          64 |           7.92 |       9.80 |       8.27 |
| pdt    | exact    |    130 |     14.49 |       15.46 |           5 |          35.91 |      14.15 |      13.44 |
| pdt    | godel    |    130 |     16.73 |       17.45 |          23 |          13.41 |      14.22 |      13.03 |
| pdt    | naive    |    130 |     16.22 |       16.98 |           6 |          35.91 |      15.82 |      13.76 |
| pdt    | ste      |    130 |     32.01 |       32.01 |           0 |           0.00 |      19.86 |      15.28 |
| pdt    | wthresh  |    130 |     15.72 |       16.52 |          39 |          32.16 |      14.22 |      12.72 |
| rl     | exact    |    130 |     11.58 |       12.33 |           6 |          30.11 |      10.91 |       9.61 |
| rl     | godel    |    130 |     17.24 |       19.34 |          35 |          17.43 |      12.46 |      11.06 |
| rl     | naive    |    130 |     13.84 |       13.87 |          15 |           0.71 |      12.92 |      10.02 |
| rl     | ste      |    130 |     31.48 |       31.48 |           0 |           0.00 |      15.87 |      12.53 |
| rl     | wthresh  |    130 |     12.25 |       12.97 |          61 |           7.08 |      12.00 |       9.58 |

T1 rounding above F(theta) in 0 of 1950 runs (theorem: 0).

Instances where a method reaches the best polished error (of 39):

| method   |   best_or_tied |
|:---------|---------------:|
| exact    |             23 |
| godel    |             10 |
| naive    |             18 |
| ste      |              6 |
| wthresh  |             23 |

Two-phase hybrid vs exact (polished %, same seeds): better on 23, worse on 12 of 39 instances.

| task   |   runs |   hybrid |   exact |
|:-------|-------:|---------:|--------:|
| cl     |    130 |     8.08 |    8.29 |
| pdt    |    130 |    13.28 |   13.44 |
| rl     |    130 |     9.24 |    9.61 |


## E2 — gradient + polish vs MIP optimum (training errors, full data)

Errors (counts). grad: exact relaxation + T1 + polish, 10 seeds per init; uniform = U(0, 0.15), prototype pools item scales 0.1/0.3/0.5. HiGHS: omegaps cold MIP 1 h, 4 threads. Gurobi: cold, 20 min, 16 threads (bound = proven lower bound).

| dataset   | circuit   |   grad_runs |   uniform_best |   uniform_median |   proto_best |   proto_median |   grad_best |   grad_median_s |   highs | highs_opt   |   highs_gap |   highs_s |   gurobi |   gurobi_bound | gurobi_opt   |   gurobi_s |
|:----------|:----------|------------:|---------------:|-----------------:|-------------:|---------------:|------------:|----------------:|--------:|:------------|------------:|----------:|---------:|---------------:|:-------------|-----------:|
| audi      | cl        |          40 |            3.0 |              4.0 |          0.0 |            0.5 |         0.0 |            34.2 |       0 | True        |         0.0 |      12.2 |      0.0 |            0.0 | True         |        5.0 |
| audi      | rl        |          40 |            9.0 |             15.5 |          0.0 |            1.0 |         0.0 |            32.2 |       0 | True        |         0.0 |     125.8 |      0.0 |            0.0 | True         |       32.4 |
| audi      | pdt       |          40 |            5.0 |             29.0 |          2.0 |            7.0 |         2.0 |             3.2 |       0 | True        |         0.0 |     131.3 |      0.0 |            0.0 | True         |        7.1 |
| audi      | cl-soft   |          40 |            2.0 |              3.0 |          2.0 |            4.0 |         2.0 |            69.8 |       0 | True        |         0.0 |       2.3 |      0.0 |            0.0 | True         |        0.8 |
| audi      | rl-soft   |          40 |            2.0 |              3.0 |          2.0 |            3.0 |         2.0 |            70.8 |       0 | True        |         0.0 |       2.6 |      0.0 |            0.0 | True         |        1.4 |
| aust      | cl        |          40 |           62.0 |             67.0 |         59.0 |           67.0 |        59.0 |             2.7 |      72 | False       |         1.0 |    3600.3 |     45.0 |            0.0 | False        |     1200.3 |
| aust      | rl        |          40 |           61.0 |             71.0 |         61.0 |           69.5 |        61.0 |             3.3 |      85 | False       |         1.0 |    3600.9 |     46.0 |            0.0 | False        |     1200.4 |
| aust      | pdt       |          40 |           69.0 |             89.0 |         67.0 |           86.0 |        67.0 |             3.8 |      71 | False       |         1.0 |    3601.4 |     66.0 |            0.0 | False        |     1200.2 |
| aust      | cl-soft   |          40 |           47.0 |             59.5 |         54.0 |           64.0 |        47.0 |           118.0 |      47 | False       |         1.0 |    3600.2 |     30.0 |            0.0 | False        |     1201.1 |
| aust      | rl-soft   |          40 |           52.0 |             59.0 |         57.0 |           76.5 |        52.0 |           116.0 |     106 | False       |         1.0 |    3600.6 |     41.0 |            0.0 | False        |     1200.2 |
| hecl      | cl        |          40 |           28.0 |             32.0 |         27.0 |           31.5 |        27.0 |             2.2 |      32 | False       |         1.0 |    3600.1 |     22.0 |            0.0 | False        |     1200.4 |
| hecl      | rl        |          40 |           29.0 |             34.0 |         28.0 |           40.5 |        28.0 |             2.7 |      39 | False       |         1.0 |    3600.5 |     30.0 |            0.0 | False        |     1200.1 |
| hecl      | pdt       |          40 |           40.0 |             44.5 |         44.0 |           54.0 |        40.0 |             3.3 |      44 | False       |         1.0 |    3600.1 |     39.0 |            0.0 | False        |     1200.1 |
| hecl      | cl-soft   |          40 |           20.0 |             22.0 |         19.0 |           23.0 |        19.0 |            50.9 |      14 | False       |         1.0 |    3600.1 |      4.0 |            0.0 | False        |     1200.1 |
| hecl      | rl-soft   |          40 |           17.0 |             21.0 |         19.0 |           26.5 |        17.0 |            49.8 |      35 | False       |         1.0 |    3600.2 |      2.0 |            0.0 | False        |     1200.3 |
| hepa      | cl        |          40 |            6.0 |              9.5 |          5.0 |            9.0 |         5.0 |             2.0 |       6 | False       |         1.0 |    3600.1 |      4.0 |            0.0 | False        |     1200.0 |
| hepa      | rl        |          40 |            9.0 |             13.5 |          7.0 |           13.0 |         7.0 |             2.5 |       0 | True        |         0.0 |     329.8 |      0.0 |            0.0 | True         |       33.6 |
| hepa      | pdt       |          40 |           12.0 |             16.0 |         12.0 |           16.5 |        12.0 |             3.0 |       6 | False       |         0.8 |    3600.1 |      5.0 |            1.1 | False        |     1200.0 |
| hepa      | cl-soft   |          40 |           10.0 |             14.5 |          6.0 |            9.0 |         6.0 |            19.0 |       0 | True        |         0.0 |      75.5 |      0.0 |            0.0 | True         |        2.1 |
| hepa      | rl-soft   |          40 |            7.0 |             11.5 |          9.0 |           11.5 |         7.0 |            19.9 |       0 | True        |         0.0 |     126.2 |      0.0 |            0.0 | True         |        2.7 |
| krkp      | cl        |          40 |          110.0 |            175.5 |         71.0 |          145.5 |        71.0 |             4.2 |     125 | False       |         1.0 |    4437.3 |    137.0 |            0.0 | False        |     1200.6 |
| krkp      | rl        |          40 |          110.0 |            174.5 |        115.0 |          180.0 |       110.0 |             5.7 |     190 | False       |         1.0 |    3600.6 |   1012.0 |            0.0 | False        |     1202.8 |
| krkp      | pdt       |          40 |          175.0 |            180.0 |        106.0 |          180.0 |       106.0 |             5.2 |     743 | False       |         1.0 |    3738.3 |    664.0 |            0.0 | False        |     1200.3 |
| krkp      | cl-soft   |          40 |           84.0 |            109.5 |         98.0 |          174.5 |        84.0 |           260.8 |     145 | False       |         1.0 |    3600.7 |    108.0 |            0.0 | False        |     1200.3 |
| krkp      | rl-soft   |          40 |           75.0 |            159.0 |        114.0 |          201.0 |        75.0 |           257.8 |     459 | False       |         1.0 |    3600.4 |    552.0 |            0.0 | False        |     1200.3 |
| lymp      | cl        |          40 |            8.0 |             11.5 |          7.0 |           12.0 |         7.0 |             2.0 |       6 | False       |         1.0 |    3600.1 |      6.0 |            0.0 | False        |     1200.5 |
| lymp      | rl        |          40 |            9.0 |             13.5 |          9.0 |           16.0 |         9.0 |             2.5 |      11 | False       |         1.0 |    3600.1 |      6.0 |            0.0 | False        |     1200.1 |
| lymp      | pdt       |          40 |           18.0 |             21.0 |         16.0 |           24.5 |        16.0 |             3.1 |      16 | False       |         0.9 |    3600.1 |     17.0 |            1.3 | False        |     1200.1 |
| lymp      | cl-soft   |          40 |            5.0 |             10.0 |          4.0 |            6.0 |         4.0 |            18.7 |       0 | True        |         0.0 |     220.8 |      0.0 |            0.0 | True         |        8.3 |
| lymp      | rl-soft   |          40 |            2.0 |              5.0 |          2.0 |            8.0 |         2.0 |            19.4 |       0 | True        |         0.0 |     107.4 |      0.0 |            0.0 | True         |        3.0 |
| mush      | cl        |          40 |          112.0 |            186.0 |          0.0 |          176.0 |         0.0 |             9.7 |    3916 | False       |         1.0 |    6119.0 |   2104.0 |            0.0 | False        |     1202.2 |
| mush      | rl        |          40 |          168.0 |            176.0 |         80.0 |          186.0 |        80.0 |            14.1 |    4207 | False       |         1.0 |    6771.1 |   3696.0 |            0.0 | False        |     1207.4 |
| mush      | pdt       |          40 |          216.0 |            736.0 |        200.0 |          648.0 |       200.0 |            12.6 |    3916 | False       |         1.0 |    4140.1 |   3916.0 |            0.0 | False        |     1202.1 |
| mush      | cl-soft   |          40 |            0.0 |              0.0 |          0.0 |            0.0 |         0.0 |           545.2 |       0 | True        |         0.0 |      34.2 |      0.0 |            0.0 | True         |       15.9 |
| mush      | rl-soft   |          40 |            0.0 |              1.0 |          0.0 |           22.0 |         0.0 |           556.0 |       0 | True        |         0.0 |      58.5 |      0.0 |            0.0 | True         |     1148.7 |
| prtu      | cl        |          40 |           50.0 |             53.0 |         38.0 |           44.0 |        38.0 |             2.1 |      34 | False       |         0.6 |    3600.2 |     34.0 |           23.8 | False        |     1200.3 |
| prtu      | rl        |          40 |           44.0 |             49.5 |         38.0 |           46.5 |        38.0 |             2.6 |      36 | False       |         0.6 |    3600.2 |     36.0 |           15.0 | False        |     1200.8 |
| prtu      | pdt       |          40 |           53.0 |             55.5 |         47.0 |           56.0 |        47.0 |             3.3 |      45 | False       |         0.4 |    3600.2 |     43.0 |           43.0 | True         |      670.1 |
| prtu      | cl-soft   |          40 |           38.0 |             44.0 |         41.0 |           46.0 |        38.0 |            13.6 |      32 | False       |         0.5 |    3600.1 |     29.0 |           15.0 | False        |     1202.7 |
| prtu      | rl-soft   |          40 |           47.0 |             55.5 |         45.0 |           53.0 |        45.0 |            14.7 |      39 | False       |         0.6 |    3600.2 |     26.0 |           15.0 | False        |     1200.6 |
| soyb      | cl        |          40 |           92.0 |             92.0 |         16.0 |           26.0 |        16.0 |             2.4 |      16 | False       |         0.9 |    3601.1 |     16.0 |            2.0 | False        |     1200.2 |
| soyb      | rl        |          40 |           72.0 |             92.0 |         16.0 |           40.5 |        16.0 |             2.8 |      21 | False       |         0.9 |    3600.2 |     16.0 |            2.0 | False        |     1200.3 |
| soyb      | pdt       |          40 |           87.0 |             92.0 |         43.0 |           87.0 |        43.0 |             3.5 |      38 | False       |         0.9 |    3600.2 |     40.0 |            3.5 | False        |     1200.4 |
| soyb      | cl-soft   |          40 |           36.0 |             92.0 |         19.0 |           26.5 |        19.0 |            23.4 |       6 | False       |         0.7 |    3600.3 |      5.0 |            5.0 | True         |      961.6 |
| soyb      | rl-soft   |          40 |           60.0 |             92.0 |         11.0 |           30.0 |        11.0 |            24.6 |       9 | False       |         0.9 |    3600.2 |      7.0 |            2.0 | False        |     1200.4 |
| spli      | cl        |          40 |          537.0 |            917.5 |        500.0 |          574.0 |       500.0 |            10.4 |    1535 | False       |         1.0 |    3602.7 |   1541.0 |            1.0 | False        |     1204.3 |
| spli      | rl        |          40 |          508.0 |            509.0 |        117.0 |          333.0 |       117.0 |            10.9 |    1655 | False       |         1.0 |    3605.1 |   1153.0 |            1.0 | False        |     1204.8 |
| spli      | pdt       |          40 |          508.0 |            509.0 |        172.0 |          509.0 |       172.0 |            12.3 |    1655 | False       |         1.0 |    3606.5 |    947.0 |            1.0 | False        |     1203.1 |
| spli      | cl-soft   |          40 |          145.0 |            157.0 |        143.0 |          164.5 |       143.0 |           881.0 |    1650 | False       |         1.0 |    3601.8 |    559.0 |            1.0 | False        |     1200.4 |
| spli      | rl-soft   |          40 |          132.0 |            162.5 |         81.0 |          171.0 |        81.0 |           861.6 |     491 | False       |         1.0 |    3601.8 |   1473.0 |            1.0 | False        |     1200.2 |
| ttt       | cl        |          40 |          332.0 |            332.0 |        156.0 |          220.5 |       156.0 |             2.3 |      92 | False       |         1.0 |    3600.2 |     92.0 |            0.0 | False        |     1200.4 |
| ttt       | rl        |          40 |          246.0 |            332.0 |        154.0 |          271.0 |       154.0 |             2.9 |     168 | False       |         1.0 |    3600.3 |    187.0 |            0.0 | False        |     1200.1 |
| ttt       | pdt       |          40 |          282.0 |            332.0 |        245.0 |          282.0 |       245.0 |             3.2 |     244 | False       |         1.0 |    3644.4 |    249.0 |            0.0 | False        |     1200.1 |
| ttt       | cl-soft   |          40 |          187.0 |            248.5 |        165.0 |          240.0 |       165.0 |            18.7 |     164 | False       |         1.0 |    3600.4 |    112.0 |            0.0 | False        |     1200.5 |
| ttt       | rl-soft   |          40 |          189.0 |            240.0 |        164.0 |          240.0 |       164.0 |            18.9 |     181 | False       |         1.0 |    3600.5 |     97.0 |            0.0 | False        |     1200.1 |
| vote      | cl        |          40 |           17.0 |             20.0 |         12.0 |           18.0 |        12.0 |             2.0 |       8 | False       |         1.0 |    3600.1 |      7.0 |            0.0 | False        |     1200.1 |
| vote      | rl        |          40 |            9.0 |             17.0 |          9.0 |           16.5 |         9.0 |             2.6 |       7 | False       |         1.0 |    3600.2 |      6.0 |            0.0 | False        |     1200.2 |
| vote      | pdt       |          40 |           14.0 |             16.0 |         12.0 |           19.0 |        12.0 |             3.0 |      11 | False       |         0.9 |    3601.0 |     11.0 |            3.9 | False        |     1200.1 |
| vote      | cl-soft   |          40 |           10.0 |             12.0 |          7.0 |           11.0 |         7.0 |            18.5 |       0 | True        |         0.0 |     749.8 |      0.0 |            0.0 | True         |       45.5 |
| vote      | rl-soft   |          40 |           10.0 |             14.5 |          9.0 |           14.0 |         9.0 |            18.9 |       0 | True        |         0.0 |    3248.1 |      0.0 |            0.0 | True         |       36.7 |
| zoo       | cl        |          40 |            0.0 |              0.0 |          0.0 |            0.0 |         0.0 |             1.7 |       0 | True        |         0.0 |       0.5 |      0.0 |            0.0 | True         |        0.1 |
| zoo       | rl        |          40 |            0.0 |              0.0 |          0.0 |            0.0 |         0.0 |             2.2 |       0 | True        |         0.0 |       1.4 |      0.0 |            0.0 | True         |        0.4 |
| zoo       | pdt       |          40 |            0.0 |              0.0 |          0.0 |            0.0 |         0.0 |             2.7 |       0 | True        |         0.0 |       0.6 |      0.0 |            0.0 | True         |        0.1 |
| zoo       | cl-soft   |          40 |            0.0 |              0.0 |          0.0 |            0.0 |         0.0 |             7.3 |       0 | True        |         0.0 |       0.1 |      0.0 |            0.0 | True         |        0.1 |
| zoo       | rl-soft   |          40 |            0.0 |              0.0 |          0.0 |            0.0 |         0.0 |             7.5 |       0 | True        |         0.0 |       0.3 |      0.0 |            0.0 | True         |        0.3 |

Gradient best matches or beats the best MIP incumbent on 27 of 65 circuits; strictly better on 15.

Gradient best proven optimal (equals Gurobi bound) on 10 of 65.


## E3 — does a gradient warm start help the MIP?

HiGHS (omegaps): cold = E2 (1 h); warm = gradient model as start (1 h); lb1 = local branching radius 20 (10 min); lb2 = warm from lb1 (50 min). pd = HiGHS primal-dual integral (lower is better). Gurobi: cold (E2, 20 min) vs warm (10 min); pi = primal integral over the first 10 min w.r.t. the better of the two.

| dataset   | circuit   |   grad_model |   cold | cold_opt   |   cold_pd |   warm | warm_opt   |   warm_pd |   lb2 | lb2_opt   |   lb2_pd |   lb1 |   grb_cold |   grb_cold_bound |   grb_warm |   grb_warm_bound |   grb_cold_at_T |   grb_cold_pi |   grb_warm_pi |
|:----------|:----------|-------------:|-------:|:-----------|----------:|-------:|:-----------|----------:|------:|:----------|---------:|------:|-----------:|-----------------:|-----------:|-----------------:|----------------:|--------------:|--------------:|
| audi      | cl        |            0 |      0 | True       |      12.1 |      0 | True       |       8.3 |     0 | True      |      8.0 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |           4.9 |         nan   |
| audi      | rl        |            1 |      0 | True       |     125.7 |      0 | True       |      21.1 |     0 | True      |     19.4 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |          32.3 |         600.0 |
| audi      | pdt       |            3 |      0 | True       |     131.2 |      0 | True       |     296.1 |     0 | True      |      8.2 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |           7.0 |          38.1 |
| audi      | cl-soft   |            3 |      0 | True       |       2.1 |      0 | True       |       1.1 |     0 | True      |      0.9 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |            57.0 |         600.0 |           0.3 |
| audi      | rl-soft   |            2 |      0 | True       |       2.5 |      0 | True       |       1.5 |     0 | True      |      1.4 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |           1.4 |           1.6 |
| aust      | cl        |           62 |     72 | False      |    3600.1 |     58 | False      |    3600.2 |    58 | False     |   3000.1 |    62 |       45.0 |              0.0 |       50.0 |              0.0 |            46.0 |         110.9 |         100.2 |
| aust      | rl        |           61 |     85 | False      |    3600.7 |     61 | False      |    3601.8 |    61 | False     |   3009.6 |    61 |       46.0 |              0.0 |       55.0 |              0.0 |            49.0 |          88.4 |          91.9 |
| aust      | pdt       |           67 |     71 | False      |    3601.2 |     66 | False      |    3623.0 |    66 | False     |   3000.0 |    67 |       66.0 |              0.0 |       63.0 |              0.0 |            69.0 |         109.2 |          17.3 |
| aust      | cl-soft   |           61 |     47 | False      |    3600.0 |     61 | False      |    3600.0 |    56 | False     |   3000.0 |    56 |       30.0 |              0.0 |       43.0 |              0.0 |            37.0 |         100.8 |         162.0 |
| aust      | rl-soft   |           64 |    106 | False      |    3600.4 |     62 | False      |    3600.0 |    59 | False     |   3000.2 |    59 |       41.0 |              0.0 |       45.0 |              0.0 |            46.0 |         129.9 |          56.9 |
| hecl      | cl        |           29 |     32 | False      |    3600.1 |     29 | False      |    3600.0 |    26 | False     |   3000.1 |    28 |       22.0 |              0.0 |       23.0 |              0.0 |            22.0 |          19.0 |          56.9 |
| hecl      | rl        |           29 |     39 | False      |    3600.4 |     29 | False      |    3600.1 |    29 | False     |   3000.2 |    29 |       30.0 |              0.0 |       23.0 |              0.0 |            31.0 |         206.3 |          25.6 |
| hecl      | pdt       |           44 |     44 | False      |    3600.1 |     39 | False      |    3600.0 |    39 | False     |   3002.0 |    40 |       39.0 |              0.0 |       39.0 |              0.0 |            39.0 |          17.3 |           2.5 |
| hecl      | cl-soft   |           21 |     14 | False      |    3600.0 |      7 | False      |    3600.0 |    14 | False     |   3000.0 |    15 |        4.0 |              0.0 |        5.0 |              0.0 |             4.0 |         164.7 |         210.0 |
| hecl      | rl-soft   |           23 |     35 | False      |    3600.1 |     18 | False      |    3600.0 |    17 | False     |   3000.1 |    20 |        2.0 |              0.0 |        3.0 |              0.0 |             4.0 |         329.4 |         226.5 |
| hepa      | cl        |            7 |      6 | False      |    3600.0 |      5 | False      |    3600.0 |     5 | False     |   3000.0 |     7 |        4.0 |              0.0 |        3.0 |              0.0 |             4.0 |         244.9 |         122.6 |
| hepa      | rl        |           10 |      0 | True       |     329.8 |      0 | True       |     305.7 |     0 | True      |    275.2 |     2 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |          33.4 |          39.3 |
| hepa      | pdt       |           12 |      6 | False      |    3575.0 |      5 | False      |    3499.7 |     7 | False     |   3000.0 |     8 |        5.0 |              1.1 |        7.0 |              0.6 |             5.0 |          28.5 |         181.2 |
| hepa      | cl-soft   |            7 |      0 | True       |      75.4 |      0 | True       |      37.6 |     0 | True      |      0.3 |     2 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |           2.1 |           1.8 |
| hepa      | rl-soft   |            9 |      0 | True       |     126.1 |      0 | True       |      26.2 |     0 | True      |    245.5 |     6 |        0.0 |              0.0 |        0.0 |              0.0 |             1.0 |         600.0 |         600.0 |
| krkp      | cl        |           71 |    125 | False      |    4437.0 |     71 | False      |    5844.4 |    71 | False     |   3001.0 |    71 |      137.0 |              0.0 |       71.0 |              0.0 |           252.0 |         538.4 |          11.7 |
| krkp      | rl        |          115 |    190 | False      |    3600.1 |    115 | False      |    3603.1 |   107 | False     |   3000.8 |   107 |     1012.0 |              0.0 |      115.0 |              0.0 |          1499.0 |         556.6 |          13.6 |
| krkp      | pdt       |          175 |    743 | False      |    3738.1 |    175 | False      |    3604.8 |   175 | False     |   3000.2 |   175 |      664.0 |              0.0 |      175.0 |              0.0 |          1455.0 |         529.6 |           7.5 |
| krkp      | cl-soft   |          113 |    145 | False      |    3600.2 |    113 | False      |    3600.1 |   105 | False     |   3000.2 |   105 |      108.0 |              0.0 |      113.0 |              0.0 |           285.0 |         380.5 |           5.2 |
| krkp      | rl-soft   |          177 |    459 | False      |    3600.1 |    168 | False      |    3601.2 |   168 | False     |   3000.9 |   177 |      552.0 |              0.0 |      176.0 |              0.0 |           945.0 |         497.8 |          10.7 |
| lymp      | cl        |           10 |      6 | False      |    3600.0 |      6 | False      |    3600.0 |     7 | False     |   3000.1 |     8 |        6.0 |              0.0 |        6.0 |              0.0 |             6.0 |          17.2 |           1.5 |
| lymp      | rl        |           13 |     11 | False      |    3600.0 |     10 | False      |    3600.0 |    12 | False     |   3000.2 |    12 |        6.0 |              0.0 |        8.0 |              0.0 |             6.0 |          57.6 |         157.8 |
| lymp      | pdt       |           16 |     16 | False      |    3593.2 |     16 | False      |    3600.0 |    16 | False     |   3000.0 |    16 |       17.0 |              1.3 |       16.0 |              0.1 |            17.0 |          41.5 |           0.3 |
| lymp      | cl-soft   |            4 |      0 | True       |     220.8 |      0 | True       |       0.3 |     0 | True      |      0.2 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             1.0 |         600.0 |         600.0 |
| lymp      | rl-soft   |            7 |      0 | True       |     107.4 |      0 | True       |       0.6 |     0 | True      |      0.6 |     4 |        0.0 |              0.0 |        0.0 |              0.0 |             1.0 |         600.0 |           7.6 |
| mush      | cl        |            0 |   3916 | False      |    6117.0 |      0 | True       |    2323.9 |     0 | True      |   2417.2 |     0 |     2104.0 |              0.0 |        0.0 |              0.0 |          2104.0 |         600.0 |         nan   |
| mush      | rl        |           80 |   4207 | False      |    6768.8 |      8 | False      |    6947.0 |     8 | False     |   3001.3 |    80 |     3696.0 |              0.0 |       80.0 |              0.0 |          3696.0 |         591.7 |         127.9 |
| mush      | pdt       |          488 |   3916 | False      |    4138.9 |    488 | False      |    4273.7 |   488 | False     |   4108.8 |   488 |     3916.0 |              0.0 |      488.0 |              0.0 |          3916.0 |         534.8 |          50.1 |
| mush      | cl-soft   |            0 |      0 | True       |      32.8 |      0 | True       |      22.0 |     0 | True      |     21.7 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |          15.7 |         nan   |
| mush      | rl-soft   |            0 |      0 | True       |      57.0 |      0 | True       |      61.9 |     0 | True      |     61.5 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |           561.0 |         600.0 |         nan   |
| prtu      | cl        |           41 |     34 | False      |    2072.7 |     34 | False      |    2116.8 |    34 | False     |   1678.0 |    34 |       34.0 |             23.8 |       34.0 |             15.0 |            34.0 |           6.2 |           2.0 |
| prtu      | rl        |           38 |     36 | False      |    2146.2 |     34 | False      |    2052.6 |    34 | False     |   1688.4 |    37 |       36.0 |             15.0 |       35.0 |             15.0 |            36.0 |          35.5 |           2.8 |
| prtu      | pdt       |           53 |     45 | False      |    2107.0 |     43 | True       |    1836.4 |    43 | False     |   1646.3 |    45 |       43.0 |             43.0 |       43.0 |             43.0 |            45.0 |          29.2 |          14.0 |
| prtu      | cl-soft   |           42 |     32 | False      |    2200.4 |     31 | False      |    1963.9 |    32 | False     |   1654.7 |    36 |       29.0 |             15.0 |       27.0 |             15.0 |            31.0 |          86.1 |          24.2 |
| prtu      | rl-soft   |           48 |     39 | False      |    2673.9 |     35 | False      |    2915.0 |    36 | False     |   2760.9 |    40 |       26.0 |             15.0 |       32.0 |             15.0 |            26.0 |          19.2 |         123.6 |
| soyb      | cl        |           21 |     16 | False      |    3284.4 |     21 | False      |    3281.3 |    21 | False     |   2725.5 |    21 |       16.0 |              2.0 |       16.0 |              2.0 |            16.0 |           8.2 |           3.4 |
| soyb      | rl        |           26 |     21 | False      |    3300.3 |     19 | False      |    3287.6 |    19 | False     |   2752.5 |    26 |       16.0 |              2.0 |       16.0 |              2.0 |            16.0 |         114.9 |          23.1 |
| soyb      | pdt       |           67 |     38 | False      |    3466.5 |     40 | False      |    3439.7 |    38 | False     |   2851.0 |    45 |       40.0 |              3.5 |       41.0 |              2.0 |            40.0 |          25.0 |          23.8 |
| soyb      | cl-soft   |           18 |      6 | False      |    2943.1 |      5 | False      |    2518.7 |     6 | False     |   2204.5 |    11 |        5.0 |              5.0 |        6.0 |              2.0 |             6.0 |          32.2 |          13.0 |
| soyb      | rl-soft   |           30 |      9 | False      |    3393.2 |     11 | False      |    3377.1 |    10 | False     |   2905.7 |    21 |        7.0 |              2.0 |        7.0 |              2.0 |             7.0 |          48.3 |          90.5 |
| spli      | cl        |          512 |   1535 | False      |    3600.3 |    512 | False      |    3626.5 |   512 | False     |   3170.7 |   512 |     1541.0 |              1.0 |      512.0 |              1.0 |          1541.0 |         442.8 |          66.0 |
| spli      | rl        |          172 |   1655 | False      |    3603.5 |    172 | False      |    3603.2 |   172 | False     |   3002.2 |   172 |     1153.0 |              1.0 |      172.0 |              1.0 |          1318.0 |         550.2 |          73.7 |
| spli      | pdt       |          508 |   1655 | False      |    3605.2 |    508 | False      |    3603.4 |   508 | False     |   3003.2 |   508 |      947.0 |              1.0 |      496.0 |              1.0 |          1098.0 |         414.6 |          47.8 |
| spli      | cl-soft   |          147 |   1650 | False      |    3600.3 |    147 | False      |    3600.1 |   147 | False     |   3001.1 |   147 |      559.0 |              1.0 |      147.0 |              1.0 |           597.0 |         471.8 |           8.1 |
| spli      | rl-soft   |          145 |    491 | False      |    3600.4 |    145 | False      |    3600.0 |   145 | False     |   3000.0 |   145 |     1473.0 |              1.0 |      145.0 |              1.0 |          1473.0 |         544.4 |           7.9 |
| ttt       | cl        |          156 |     92 | False      |    3600.1 |     92 | False      |    3600.2 |    92 | False     |   3000.1 |    92 |       92.0 |              0.0 |       92.0 |              0.0 |            92.0 |          88.9 |          11.7 |
| ttt       | rl        |          252 |    168 | False      |    3600.1 |    252 | False      |    3600.5 |   252 | False     |   3032.8 |   252 |      187.0 |              0.0 |      252.0 |              0.0 |           229.0 |         109.5 |          56.3 |
| ttt       | pdt       |          278 |    244 | False      |    3644.4 |    244 | False      |    3600.1 |   244 | False     |   3000.2 |   246 |      249.0 |              0.0 |      228.0 |              0.0 |           249.0 |          79.7 |          37.4 |
| ttt       | cl-soft   |          187 |    164 | False      |    3600.2 |    187 | False      |    3600.0 |   187 | False     |   3000.3 |   187 |      112.0 |              0.0 |      133.0 |              0.0 |           114.0 |         105.5 |         114.9 |
| ttt       | rl-soft   |          164 |    181 | False      |    3600.4 |    164 | False      |    3600.1 |   164 | False     |   3000.1 |   164 |       97.0 |              0.0 |      151.0 |              0.0 |           148.0 |          39.6 |          47.1 |
| vote      | cl        |           12 |      8 | False      |    3600.0 |      8 | False      |    3600.0 |     8 | False     |   3000.1 |     8 |        7.0 |              0.0 |        7.0 |              0.0 |             7.0 |          14.4 |          27.0 |
| vote      | rl        |           12 |      7 | False      |    3600.1 |      8 | False      |    3600.1 |     8 | False     |   3000.1 |    11 |        6.0 |              0.0 |        6.0 |              0.0 |             7.0 |         141.7 |          35.9 |
| vote      | pdt       |           15 |     11 | False      |    3600.8 |     11 | False      |    3595.5 |    11 | True      |   2705.8 |    11 |       11.0 |              3.9 |       11.0 |              0.6 |            12.0 |          59.8 |           6.3 |
| vote      | cl-soft   |           10 |      0 | True       |     749.7 |      0 | True       |    1256.4 |     0 | True      |    914.6 |     4 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |          45.5 |         600.0 |
| vote      | rl-soft   |           11 |      0 | True       |    3247.9 |      5 | False      |    3600.1 |     0 | True      |   2577.9 |     8 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |          36.6 |          40.2 |
| zoo       | cl        |            0 |      0 | True       |       0.5 |      0 | True       |       0.4 |     0 | True      |      0.4 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |           0.1 |         nan   |
| zoo       | rl        |            0 |      0 | True       |       1.4 |      0 | True       |       0.9 |     0 | True      |      0.9 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |           0.4 |         nan   |
| zoo       | pdt       |            0 |      0 | True       |       0.6 |      0 | True       |       0.5 |     0 | True      |      0.6 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |           0.1 |         nan   |
| zoo       | cl-soft   |            0 |      0 | True       |       0.1 |      0 | True       |       0.1 |     0 | True      |      0.1 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             0.0 |           0.1 |         nan   |
| zoo       | rl-soft   |            0 |      0 | True       |       0.3 |      0 | True       |       0.2 |     0 | True      |      0.2 |     0 |        0.0 |              0.0 |        0.0 |              0.0 |             2.0 |         600.0 |         nan   |

HiGHS final error: warm < cold on 32, equal 25, worse 8 (of 65). Proved optimal: cold 19, warm 20.

HiGHS P-D integral lower with warm start on 43 of 65; median ratio warm/cold 1.00.

Local branching then warm (lb2) vs warm: better 9, equal 49, worse 7.

Gurobi warm (10 min) vs cold after 20 min: better 20, equal 28, worse 17 (of 65).

At the same 10 min horizon: warm better 33, equal 20, worse 12 (of 65; cold runs without an incumbent by 10 min: 0).

Gurobi primal integral lower with warm start on 37 of 56.


## E4 — planted m-of-n concepts: alpha-gates vs DNFs

Pilot (initialisation study, 3 restarts each):

| variant         |   runs |   recovered |   train_error |   secs |
|:----------------|-------:|------------:|--------------:|-------:|
| proto0.3-one    |     42 |       0.571 |         0.069 | 14.516 |
| unif0.5-one-ent |     42 |       0.548 |         0.065 | 13.888 |
| unif0.5-one     |     42 |       0.500 |         0.067 | 13.864 |
| unif0.5-flat    |     42 |       0.476 |         0.074 | 13.864 |
| unif0.3-flat    |     42 |       0.452 |         0.074 | 13.931 |
| unif0.5-mid     |     42 |       0.452 |         0.072 | 13.728 |
| unif0.15-one    |     42 |       0.310 |         0.093 | 13.856 |

alpha-gate (k = 1, 15 restarts over the init portfolio) recovery rate of the exact planted (J, m):

|   n |   noise |   configs |   runs |   recovered |   test_error |    secs |
|----:|--------:|----------:|-------:|------------:|-------------:|--------:|
|   6 |   0.000 |         6 |     30 |       0.633 |        0.010 | 218.652 |
|   6 |   0.050 |         6 |     30 |       0.567 |        0.063 |  78.037 |
|   6 |   0.100 |         6 |     30 |       0.600 |        0.105 | 129.793 |
|  10 |   0.000 |        10 |     50 |       0.580 |        0.003 | 203.675 |
|  10 |   0.050 |        10 |     50 |       0.580 |        0.053 | 129.045 |
|  10 |   0.100 |        10 |     50 |       0.520 |        0.100 | 139.978 |
|  14 |   0.000 |        14 |     70 |       0.486 |        0.005 | 170.463 |
|  14 |   0.050 |        14 |     70 |       0.471 |        0.055 | 156.375 |
|  14 |   0.100 |        14 |     70 |       0.457 |        0.100 | 139.138 |

Mean test error, alpha-gate minus best DNF (k in 1,2,5,10,20), negative = alpha better; by n and m/n band:

|   noise | m_over_n   |   alpha-k1 |   best_dnf |   alpha_minus_best_dnf |
|--------:|:-----------|-----------:|-----------:|-----------------------:|
|  0.0000 | <=.25      |     0.0064 |     0.0061 |                 0.0003 |
|  0.0000 | .25-.5     |     0.0041 |     0.0991 |                -0.0950 |
|  0.0000 | .5-.75     |     0.0038 |     0.1063 |                -0.1025 |
|  0.0000 | .75-<1     |     0.0083 |     0.0151 |                -0.0068 |
|  0.0000 | =1 (AND)   |     0.0048 |     0.0004 |                 0.0044 |
|  0.0500 | <=.25      |     0.0551 |     0.0550 |                 0.0000 |
|  0.0500 | .25-.5     |     0.0546 |     0.1421 |                -0.0875 |
|  0.0500 | .5-.75     |     0.0560 |     0.1512 |                -0.0952 |
|  0.0500 | .75-<1     |     0.0602 |     0.0666 |                -0.0065 |
|  0.0500 | =1 (AND)   |     0.0550 |     0.0514 |                 0.0037 |
|  0.1000 | <=.25      |     0.1003 |     0.0993 |                 0.0011 |
|  0.1000 | .25-.5     |     0.1005 |     0.1767 |                -0.0762 |
|  0.1000 | .5-.75     |     0.0972 |     0.1906 |                -0.0934 |
|  0.1000 | .75-<1     |     0.1064 |     0.1123 |                -0.0059 |
|  0.1000 | =1 (AND)   |     0.0990 |     0.0959 |                 0.0031 |

Recovery rate by (n, m), all noise levels:

|   n |    1 |    2 |    3 |    4 |    5 |    6 |      7 |      8 |      9 |     10 |     11 |     12 |     13 |     14 |
|----:|-----:|-----:|-----:|-----:|-----:|-----:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
|   6 | 0.13 | 0.47 | 1.00 | 1.00 | 0.93 | 0.07 | nan    | nan    | nan    | nan    | nan    | nan    | nan    | nan    |
|  10 | 0.00 | 0.00 | 0.93 | 1.00 | 1.00 | 1.00 |   1.00 |   0.67 |   0.00 |   0.00 | nan    | nan    | nan    | nan    |
|  14 | 0.00 | 0.00 | 0.00 | 0.73 | 1.00 | 1.00 |   1.00 |   0.73 |   1.00 |   1.00 |   0.13 |   0.00 |   0.00 |   0.00 |


## E5 — rule sets and rule lists against baselines (10-fold CV, omegaps split)

Baseline failures/timeouts: checklist: 5

Mean test accuracy over 10 folds (omegaps rows: test accuracy per fold from fold test errors / ~N/10):

| dataset   |   brs |   cart3 |   cart5 |   checklist |   corels |   dibrl |   dibrl8 |   drnet |   grad-exact-cl |   grad-exact-cl-soft |   grad-exact-rl |   grad-exact-rl-soft |   grad-hybrid-cl |   grad-hybrid-rl |   grad-wthresh-cl |   grad-wthresh-rl |   greedyrl |   loh5 |   loh5-neg |   loh64 |   loh64-neg |   omegaps-greedy-alpha0-cl-soft |   omegaps-greedy-alpha0-rl-soft |   omegaps-greedy-cl |   omegaps-greedy-cl-soft |   omegaps-greedy-pdt |   omegaps-greedy-rl |   omegaps-greedy-rl-soft |   omegaps-mip-cl |   omegaps-mip-cl-soft |   omegaps-mip-pdt |   omegaps-mip-rl |   omegaps-mip-rl-soft |   ripper |   rlnet10 |   rlnet5 |
|:----------|------:|--------:|--------:|------------:|---------:|--------:|---------:|--------:|----------------:|---------------------:|----------------:|---------------------:|-----------------:|-----------------:|------------------:|------------------:|-----------:|-------:|-----------:|--------:|------------:|--------------------------------:|--------------------------------:|--------------------:|-------------------------:|---------------------:|--------------------:|-------------------------:|-----------------:|----------------------:|------------------:|-----------------:|----------------------:|---------:|----------:|---------:|
| audi      |  96.2 |    95.8 |    95.8 |        93.9 |     94.8 |    92.6 |     82.3 |    95.8 |            97.2 |                 93.0 |            95.4 |                 94.8 |             96.3 |             96.7 |              95.8 |              95.4 |       86.6 |   88.5 |       68.4 |    81.0 |        73.6 |                            74.1 |                            74.1 |                95.5 |                     86.8 |                 95.5 |                94.5 |                     96.4 |             93.6 |                  91.4 |              94.1 |             91.4 |                  94.5 |     95.3 |      92.1 |     94.4 |
| aust      |  85.6 |    84.9 |    86.2 |        85.3 |     86.2 |    82.7 |     87.8 |    85.8 |            87.3 |                 81.9 |            85.3 |                 82.4 |             87.5 |             86.5 |              86.8 |              86.7 |       86.4 |   84.8 |       49.3 |    84.7 |        49.0 |                            54.5 |                            54.5 |                86.0 |                     85.4 |                 86.2 |                86.3 |                     86.6 |             76.0 |                  86.0 |              69.4 |             73.5 |                  76.5 |     85.8 |      85.6 |     87.6 |
| hecl      |  79.8 |    82.1 |    75.4 |        79.4 |     79.4 |    80.4 |     78.4 |    72.9 |            78.4 |                 81.1 |            75.7 |                 82.1 |             75.4 |             76.0 |              74.0 |              75.7 |       74.0 |   78.1 |       47.9 |    76.0 |        48.3 |                            54.7 |                            54.7 |                75.0 |                     73.7 |                 77.0 |                76.3 |                     73.7 |             76.0 |                  74.7 |              73.0 |             72.3 |                  72.3 |     80.5 |      79.1 |     73.0 |
| hepa      |  73.1 |    78.2 |    74.0 |        79.6 |     78.3 |    84.0 |     81.9 |    81.8 |            78.2 |                 83.3 |            81.2 |                 78.9 |             78.3 |             78.0 |              76.1 |              79.5 |       79.6 |   83.3 |       74.2 |    81.1 |        54.4 |                            81.4 |                            81.4 |                79.3 |                     80.0 |                 80.7 |                79.3 |                     80.0 |             75.7 |                  85.0 |              84.3 |             82.9 |                  80.7 |     74.5 |      80.4 |     77.5 |
| krkp      |  94.2 |    90.4 |    94.1 |        90.6 |     90.4 |    99.5 |     97.2 |    84.3 |            97.0 |                 94.9 |            96.4 |                 93.1 |             97.2 |             96.8 |              97.5 |              96.9 |       77.8 |   94.7 |       50.1 |    95.9 |        49.9 |                            52.3 |                            52.3 |                94.3 |                     75.7 |                 90.4 |                94.3 |                     81.1 |             90.8 |                  74.8 |              63.3 |             78.1 |                  73.1 |     98.6 |      95.2 |     93.4 |
| lymp      |  79.0 |    79.8 |    82.4 |        77.1 |     83.9 |    84.5 |     76.4 |    75.1 |            78.4 |                 85.8 |            79.0 |                 81.8 |             79.0 |             76.5 |              77.0 |              79.1 |       82.5 |   74.3 |       49.3 |    75.7 |        46.7 |                            55.3 |                            55.3 |                81.3 |                     82.7 |                 81.3 |                81.3 |                     82.7 |             75.3 |                  82.0 |              76.7 |             78.7 |                  78.7 |     78.5 |      84.4 |     72.3 |
| mush      | 100.0 |    96.6 |   100.0 |        99.4 |     98.5 |   100.0 |    100.0 |   100.0 |            98.5 |                100.0 |            99.0 |                 99.7 |             99.1 |             98.9 |              99.0 |              98.7 |       91.8 |   97.7 |       50.0 |    98.2 |        48.9 |                            51.8 |                            51.8 |                98.5 |                     98.5 |                 94.2 |                98.5 |                     98.5 |             48.2 |                  99.9 |              48.2 |             48.2 |                 100.0 |    100.0 |      99.1 |     99.3 |
| prtu      |  79.8 |    78.9 |    83.3 |        79.5 |     82.5 |    77.7 |     78.0 |    80.4 |            81.3 |                 81.0 |            82.8 |                 80.4 |             82.2 |             83.7 |              81.0 |              82.2 |       79.2 |   79.5 |       82.2 |    81.6 |        80.4 |                            75.9 |                            75.9 |                82.6 |                     79.4 |                 82.6 |                82.6 |                     79.4 |             82.9 |                  78.8 |              81.5 |             81.5 |                  80.0 |     81.9 |      78.5 |     76.5 |
| soyb      |  91.9 |    91.4 |    94.6 |        95.4 |     91.3 |    96.0 |     95.6 |    93.7 |            95.4 |                 93.2 |            95.4 |                 93.8 |             95.2 |             95.9 |              95.7 |              96.0 |       85.4 |   92.5 |       92.4 |    95.7 |        90.0 |                            85.4 |                            85.4 |                85.4 |                     85.4 |                 85.4 |                85.4 |                     85.4 |             89.8 |                  94.0 |              91.7 |             89.4 |                  94.4 |     94.8 |      91.9 |     91.6 |
| spli      |  95.0 |    90.8 |    95.8 |        85.3 |     83.8 |    92.7 |     77.8 |    94.5 |            83.8 |                 91.9 |            92.8 |                 91.1 |             83.8 |             93.9 |              83.5 |              94.6 |       84.0 |   59.9 |       49.2 |    59.2 |        49.2 |                            51.9 |                            51.9 |                84.1 |                     84.6 |                 84.0 |                84.0 |                     82.0 |             48.1 |                  59.1 |              48.1 |             48.1 |                  51.8 |     95.4 |      92.1 |     90.6 |
| ttt       | 100.0 |    73.2 |    90.1 |        76.5 |     68.9 |    97.9 |     85.7 |    69.5 |            81.5 |                 82.3 |            81.1 |                 80.3 |             81.9 |             79.7 |              81.9 |              77.7 |       73.3 |   75.8 |       63.8 |    93.6 |        58.4 |                            65.4 |                            65.4 |                65.4 |                     65.4 |                 71.9 |                70.0 |                     70.0 |             78.1 |                  48.2 |              73.3 |             71.9 |                  74.3 |     99.8 |      78.8 |     75.6 |
| vote      |  94.9 |    94.0 |    94.5 |        92.0 |     94.5 |    95.9 |     95.9 |    95.4 |            94.1 |                 94.0 |            94.7 |                 93.1 |             94.0 |             95.4 |              94.0 |              95.4 |       95.6 |   94.3 |       56.5 |    94.3 |        45.1 |                            61.8 |                            61.8 |                94.1 |                     95.0 |                 95.0 |                95.7 |                     95.7 |             94.8 |                  93.0 |              94.3 |             95.7 |                  93.2 |     94.7 |      94.5 |     95.2 |
| zoo       | 100.0 |   100.0 |   100.0 |        97.0 |     97.0 |   100.0 |     99.0 |    97.0 |            99.0 |                 99.0 |            99.0 |                 99.0 |             99.0 |             99.0 |              99.0 |              99.0 |       97.0 |   99.0 |       79.5 |    99.0 |        59.5 |                            59.0 |                            59.0 |                97.0 |                     97.0 |                 97.0 |                97.0 |                     97.0 |             97.0 |                 100.0 |             100.0 |             98.0 |                  99.0 |     97.0 |      97.0 |     97.0 |

Average rank over datasets (1 = best):

| method                        |   avg_rank |
|:------------------------------|-----------:|
| dibrl                         |       8.81 |
| grad-hybrid-rl                |      11.31 |
| cart5                         |      11.42 |
| grad-wthresh-rl               |      11.50 |
| grad-exact-rl                 |      12.50 |
| ripper                        |      12.58 |
| brs                           |      12.65 |
| grad-exact-cl-soft            |      12.81 |
| dibrl8                        |      12.85 |
| grad-hybrid-cl                |      13.46 |
| grad-exact-cl                 |      13.88 |
| grad-wthresh-cl               |      15.50 |
| grad-exact-rl-soft            |      15.88 |
| rlnet10                       |      16.31 |
| drnet                         |      17.19 |
| omegaps-greedy-rl             |      17.35 |
| loh64                         |      17.69 |
| omegaps-greedy-pdt            |      17.77 |
| corels                        |      17.85 |
| cart3                         |      18.65 |
| checklist                     |      18.96 |
| omegaps-greedy-rl-soft        |      18.96 |
| omegaps-greedy-cl             |      19.42 |
| omegaps-mip-cl-soft           |      19.65 |
| loh5                          |      19.92 |
| rlnet5                        |      20.38 |
| omegaps-mip-rl-soft           |      21.27 |
| greedyrl                      |      21.27 |
| omegaps-mip-pdt               |      22.38 |
| omegaps-greedy-cl-soft        |      22.46 |
| omegaps-mip-rl                |      23.19 |
| omegaps-mip-cl                |      23.38 |
| omegaps-greedy-alpha0-rl-soft |      31.19 |
| loh5-neg                      |      31.19 |
| omegaps-greedy-alpha0-cl-soft |      31.19 |
| loh64-neg                     |      33.19 |

Model size and fit time of the baselines (means over datasets and folds):

| method    |   n_rules |   n_literals |   fit_s |
|:----------|----------:|-------------:|--------:|
| brs       |       4.3 |         12.0 |    55.9 |
| cart3     |       6.7 |         19.1 |     1.8 |
| cart5     |      17.2 |         77.5 |     1.8 |
| checklist |       1.0 |          8.1 |   463.1 |
| corels    |       2.3 |          4.5 |     6.3 |
| dibrl     |      63.9 |       2199.2 |    26.2 |
| dibrl8    |      16.0 |        680.2 |    11.9 |
| drnet     |      39.1 |        584.0 |    94.5 |
| greedyrl  |       4.5 |          4.5 |     3.1 |
| loh5      |       5.0 |        nan   |    10.0 |
| loh5-neg  |       5.0 |        nan   |    13.3 |
| loh64     |      64.0 |        nan   |    63.6 |
| loh64-neg |      64.0 |        nan   |   104.5 |
| ripper    |       5.2 |         16.3 |     1.9 |
| rlnet10   |      10.0 |        156.2 |   210.9 |
| rlnet5    |       5.0 |         59.9 |   226.1 |


## E6 — itemset trees vs DL8.5 and CART (10-fold CV)

Mean train acc (%):

| dataset   |   cart2 |   cart3 |   cart4 |   dl85-d2 |   dl85-d2-grad |   dl85-d2-grad-pairs |   dl85-d2-mined3 |   dl85-d2-pairs |   dl85-d3 |   dl85-d3-grad |   dl85-d4 |   pdt2-grad |   pdt2-greedy |   pdt2-mip |   pdt3-grad |
|:----------|--------:|--------:|--------:|----------:|---------------:|---------------------:|-----------------:|----------------:|----------:|---------------:|----------:|------------:|--------------:|-----------:|------------:|
| audi      |    94.9 |    97.3 |    98.7 |      95.4 |           99.7 |                 99.7 |             98.2 |            97.7 |      97.8 |          100.0 |      99.7 |        98.8 |          97.7 |      100.0 |        99.4 |
| aust      |    86.7 |    86.8 |    88.9 |      86.8 |           90.1 |                 90.1 |             88.7 |            88.9 |      88.9 |           92.4 |      91.5 |        89.7 |          87.0 |       69.8 |        90.7 |
| hecl      |    77.3 |    85.5 |    87.4 |      80.4 |           87.1 |                 87.2 |             86.4 |            86.0 |      86.5 |           91.7 |      92.2 |        85.2 |          82.0 |       81.0 |        88.7 |
| hepa      |    87.8 |    89.9 |    92.0 |      89.1 |           94.8 |                 95.1 |             94.4 |            92.7 |      93.4 |           98.0 |      98.3 |        92.4 |          88.3 |       95.9 |        94.6 |
| krkp      |    77.8 |    90.4 |    94.1 |      86.9 |           96.3 |                 96.3 |             94.4 |            94.1 |      93.8 |           98.6 |      95.5 |        94.7 |          90.4 |       63.9 |        95.9 |
| lymp      |    84.6 |    89.2 |    94.4 |      85.7 |           89.6 |                 89.8 |             89.6 |            89.1 |      92.3 |           96.3 |      98.3 |        87.8 |          87.2 |       88.7 |        92.5 |
| mush      |    92.7 |    96.6 |   100.0 |      96.9 |           98.3 |                 98.3 |             98.3 |            97.4 |      99.9 |          100.0 |     100.0 |        95.0 |          94.5 |       48.2 |        97.9 |
| prtu      |    82.7 |    84.7 |    87.0 |      82.8 |           86.9 |                 87.1 |             86.7 |            85.9 |      86.4 |           89.7 |      90.0 |        84.1 |          83.4 |       86.1 |        85.8 |
| soyb      |    89.7 |    92.5 |    94.5 |      91.3 |           93.8 |                 93.8 |             92.7 |            91.3 |      95.4 |           96.9 |      97.9 |        90.6 |          85.4 |       91.5 |        86.2 |
| spli      |    84.0 |    91.3 |    95.6 |      84.3 |           94.8 |                 94.8 |             94.6 |            94.0 |      93.0 |           95.8 |      93.4 |        85.1 |          84.1 |       48.1 |        94.6 |
| ttt       |    70.8 |    75.5 |    83.8 |      70.9 |           77.7 |                 77.7 |             75.5 |            75.5 |      78.3 |           85.2 |      86.3 |        73.6 |          73.9 |       74.2 |        78.5 |
| vote      |    95.6 |    96.8 |    98.0 |      96.2 |           97.2 |                 97.4 |             97.5 |            97.1 |      97.3 |           98.2 |      99.0 |        96.5 |          95.7 |       97.2 |        97.0 |
| zoo       |   100.0 |   100.0 |   100.0 |     100.0 |          100.0 |                100.0 |            100.0 |           100.0 |     100.0 |          100.0 |     100.0 |       100.0 |         100.0 |      100.0 |       100.0 |

Mean test acc (%):

| dataset   |   cart2 |   cart3 |   cart4 |   dl85-d2 |   dl85-d2-grad |   dl85-d2-grad-pairs |   dl85-d2-mined3 |   dl85-d2-pairs |   dl85-d3 |   dl85-d3-grad |   dl85-d4 |   pdt2-grad |   pdt2-greedy |   pdt2-mip |   pdt3-grad |
|:----------|--------:|--------:|--------:|----------:|---------------:|---------------------:|-----------------:|----------------:|----------:|---------------:|----------:|------------:|--------------:|-----------:|------------:|
| audi      |    94.8 |    95.8 |    94.8 |      94.8 |           95.3 |                 95.3 |             94.0 |            95.8 |      94.8 |           94.0 |      93.9 |        94.8 |          95.5 |       94.1 |        94.4 |
| aust      |    86.7 |    84.9 |    86.2 |      85.2 |           85.2 |                 85.2 |             86.7 |            86.7 |      87.6 |           86.2 |      88.8 |        86.4 |          86.2 |       69.4 |        86.4 |
| hecl      |    71.7 |    82.1 |    79.4 |      70.3 |           74.4 |                 74.7 |             77.8 |            76.7 |      79.4 |           78.8 |      78.7 |        74.6 |          77.0 |       73.0 |        80.1 |
| hepa      |    77.4 |    78.2 |    78.8 |      76.8 |           78.1 |                 80.3 |             75.9 |            76.6 |      75.2 |           79.0 |      75.3 |        73.7 |          80.7 |       84.3 |        81.0 |
| krkp      |    77.8 |    90.4 |    94.1 |      86.9 |           95.9 |                 95.9 |             94.1 |            94.1 |      93.8 |           98.4 |      95.5 |        94.5 |          90.4 |       63.3 |        96.1 |
| lymp      |    80.5 |    79.8 |    83.8 |      76.3 |           72.3 |                 72.3 |             79.7 |            79.0 |      81.1 |           77.7 |      82.4 |        74.4 |          81.3 |       76.7 |        76.3 |
| mush      |    92.7 |    96.6 |   100.0 |      96.9 |           98.3 |                 98.3 |             98.3 |            97.4 |      99.9 |          100.0 |     100.0 |        95.0 |          94.2 |       48.2 |        98.0 |
| prtu      |    81.9 |    78.9 |    82.2 |      81.9 |           83.4 |                 84.8 |             85.1 |            83.6 |      85.1 |           82.2 |      86.6 |        80.7 |          82.6 |       81.5 |        78.9 |
| soyb      |    88.9 |    91.4 |    93.0 |      91.3 |           92.1 |                 92.1 |             92.5 |            90.2 |      94.8 |           95.7 |      95.7 |        89.7 |          85.4 |       91.7 |        85.9 |
| spli      |    84.0 |    90.8 |    95.5 |      81.9 |           94.6 |                 94.6 |             94.6 |            94.0 |      92.9 |           95.5 |      92.4 |        85.3 |          84.0 |       48.1 |        94.6 |
| ttt       |    67.8 |    73.2 |    82.2 |      66.8 |           73.8 |                 73.8 |             73.9 |            72.9 |      69.7 |           80.0 |      78.4 |        73.9 |          71.9 |       73.3 |        77.3 |
| vote      |    95.6 |    94.0 |    93.8 |      95.0 |           94.3 |                 95.7 |             96.6 |            94.5 |      94.5 |           94.5 |      93.8 |        95.4 |          95.0 |       94.3 |        94.7 |
| zoo       |   100.0 |   100.0 |   100.0 |      97.0 |           97.0 |                 97.0 |             97.0 |            97.0 |      97.0 |           97.0 |      97.0 |        98.0 |          97.0 |      100.0 |        98.0 |

Size (internal nodes, items in node tests) and fit time:

| method             |   n_internal |   n_literals |   fit_s |
|:-------------------|-------------:|-------------:|--------:|
| cart2              |          2.7 |          2.7 |     2.0 |
| cart3              |          5.7 |          5.7 |     2.0 |
| cart4              |         10.5 |         10.5 |     1.9 |
| dl85-d2            |          2.8 |          2.8 |     2.3 |
| dl85-d2-grad       |          3.0 |         14.6 |   108.0 |
| dl85-d2-grad-pairs |          3.0 |         14.3 |    87.7 |
| dl85-d2-mined3     |          2.9 |          6.8 |    17.1 |
| dl85-d2-pairs      |          3.0 |          5.2 |     2.8 |
| dl85-d3            |          6.4 |          6.4 |     3.0 |
| dl85-d3-grad       |          6.4 |         26.5 |   116.7 |
| dl85-d4            |         13.2 |         13.2 |    51.5 |
| pdt2-grad          |          3.0 |         11.9 |    15.5 |
| pdt2-greedy        |        nan   |        nan   |     0.0 |
| pdt2-mip           |        nan   |        nan   |   291.2 |
| pdt3-grad          |          7.0 |         22.1 |    33.8 |


## E7 — exactly-one clustering with a minimum cluster size

Unconstrained CP 2019 objective (gradient): 364 of 390 runs reach 0 errors; 337 of those violate the minimum size (degenerate clusters).

Best of 5 seeds (feasible first, then errors, then description length) vs Gurobi (15 min, 16 threads):

| dataset   |   k |   min_frac | objective   |   grad_errors | feasible   |   grad_items |   purity |    nmi |   secs |   grb_errors |   grb_obj |   grb_bound | grb_opt   |   grb_items |
|:----------|----:|-----------:|:------------|--------------:|:-----------|-------------:|---------:|-------:|-------:|-------------:|----------:|------------:|:----------|------------:|
| audi      |   2 |       0.05 | cp2019      |          0.00 | True       |           37 |     0.74 |   0.07 |   2.01 |       nan    |      0.00 |        0.00 | True      |      nan    |
| audi      |   2 |       0.10 | cp2019      |          0.00 | True       |           11 |     0.74 |   0.07 |   2.06 |       nan    |      0.00 |        0.00 | True      |      nan    |
| audi      |   3 |       0.05 | cp2019      |          0.00 | False      |           42 |     0.75 |   0.04 |   3.81 |       nan    |      0.00 |        0.00 | True      |      nan    |
| audi      |   3 |       0.10 | cp2019      |         26.00 | True       |           48 |     0.79 |   0.04 |   2.61 |       nan    |      0.00 |        0.00 | True      |      nan    |
| audi      |   5 |       0.05 | cp2019      |         17.00 | True       |           70 |     0.88 |   0.36 |   3.26 |       nan    |      0.00 |        0.00 | True      |      nan    |
| audi      |   5 |       0.10 | cp2019      |         46.00 | True       |           84 |     0.78 |   0.03 |   2.65 |       nan    |      0.00 |        0.00 | True      |      nan    |
| aust      |   2 |       0.05 | cp2019      |         33.00 | True       |            5 |     0.53 |   0.00 |   2.44 |       nan    |      0.00 |        0.00 | True      |      nan    |
| aust      |   2 |       0.10 | cp2019      |          0.00 | True       |            7 |     0.55 |   0.00 |   3.79 |       nan    |      0.00 |        0.00 | True      |      nan    |
| aust      |   3 |       0.05 | cp2019      |          0.00 | True       |           21 |     0.67 |   0.14 |   2.90 |       nan    |      0.00 |        0.00 | True      |      nan    |
| aust      |   3 |       0.10 | cp2019      |          0.00 | True       |           18 |     0.64 |   0.05 |   4.28 |       nan    |      0.00 |        0.00 | True      |      nan    |
| aust      |   5 |       0.05 | cp2019      |         34.00 | False      |           33 |     0.53 |   0.00 |   4.95 |       nan    |      0.00 |        0.00 | True      |      nan    |
| aust      |   5 |       0.10 | cp2019      |         63.00 | True       |           32 |     0.71 |   0.10 |   3.57 |       nan    |      0.00 |        0.00 | True      |      nan    |
| hecl      |   2 |       0.05 | cp2019      |          0.00 | True       |            8 |     0.66 |   0.12 |   1.93 |       nan    |      0.00 |        0.00 | True      |      nan    |
| hecl      |   2 |       0.10 | cp2019      |          0.00 | True       |            7 |     0.65 |   0.09 |   2.48 |       nan    |      0.00 |        0.00 | True      |      nan    |
| hecl      |   3 |       0.05 | cp2019      |         21.00 | True       |           11 |     0.52 |   0.00 |   2.02 |       nan    |      0.00 |        0.00 | True      |      nan    |
| hecl      |   3 |       0.10 | cp2019      |          0.00 | False      |           13 |     0.55 |   0.07 |   2.68 |       nan    |      0.00 |        0.00 | True      |      nan    |
| hecl      |   5 |       0.05 | cp2019      |         38.00 | True       |           37 |     0.50 |   0.00 |   2.42 |       nan    |      0.00 |        0.00 | True      |      nan    |
| hecl      |   5 |       0.10 | cp2019      |         49.00 | True       |           47 |     0.61 |   0.00 |   3.11 |         0.00 |      0.00 |        0.00 | True      |       14.00 |
| hepa      |   2 |       0.05 | cp2019      |          0.00 | True       |            6 |     0.81 |   0.12 |   1.63 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| hepa      |   2 |       0.10 | cp2019      |          0.00 | True       |            8 |     0.81 |   0.00 |   1.39 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| hepa      |   3 |       0.05 | cp2019      |          0.00 | True       |           19 |     0.81 |   0.06 |   1.59 |         0.00 |      0.00 |        0.00 | True      |        7.00 |
| hepa      |   3 |       0.10 | cp2019      |          0.00 | True       |           20 |     0.81 |   0.06 |   1.59 |         0.00 |      0.00 |        0.00 | True      |        4.00 |
| hepa      |   5 |       0.05 | cp2019      |          0.00 | True       |           33 |     0.81 |   0.06 |   1.64 |         0.00 |      0.00 |        0.00 | True      |       14.00 |
| hepa      |   5 |       0.10 | cp2019      |          0.00 | True       |           36 |     0.81 |   0.07 |   2.53 |         0.00 |      0.00 |        0.00 | True      |       14.00 |
| krkp      |   2 |       0.05 | cp2019      |          0.00 | False      |            5 |     0.52 |   0.00 |   4.47 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| krkp      |   2 |       0.10 | cp2019      |          0.00 | True       |            8 |     0.53 |   0.00 |   3.59 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| krkp      |   3 |       0.05 | cp2019      |        163.00 | True       |           12 |     0.52 |   0.00 |   4.09 |         0.00 |      0.00 |        0.00 | True      |        5.00 |
| krkp      |   3 |       0.10 | cp2019      |          0.00 | True       |           20 |     0.52 |   0.00 |   3.61 |         0.00 |      0.00 |        0.00 | True      |        5.00 |
| krkp      |   5 |       0.05 | cp2019      |        113.00 | True       |           48 |     0.54 |   0.02 |   3.26 |       357.00 |    357.00 |        0.00 | False     |        4.00 |
| krkp      |   5 |       0.10 | cp2019      |          0.00 | True       |           22 |     0.58 |   0.02 |   4.57 |       357.00 |    357.00 |        0.00 | False     |        4.00 |
| lymp      |   2 |       0.05 | cp2019      |          0.00 | True       |            7 |     0.70 |   0.18 |   1.45 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| lymp      |   2 |       0.10 | cp2019      |          0.00 | True       |            7 |     0.70 |   0.18 |   1.61 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| lymp      |   3 |       0.05 | cp2019      |          0.00 | False      |           10 |     0.70 |   0.18 |   1.47 |         0.00 |      0.00 |        0.00 | True      |        6.00 |
| lymp      |   3 |       0.10 | cp2019      |         22.00 | True       |           15 |     0.51 |   0.00 |   2.01 |         0.00 |      0.00 |        0.00 | True      |        6.00 |
| lymp      |   5 |       0.05 | cp2019      |          0.00 | False      |           23 |     0.70 |   0.18 |   1.99 |         0.00 |      0.00 |        0.00 | True      |       14.00 |
| lymp      |   5 |       0.10 | cp2019      |         16.00 | True       |           27 |     0.77 |   0.25 |   1.75 |         0.00 |      0.00 |        0.00 | True      |       13.00 |
| mush      |   2 |       0.05 | cp2019      |          0.00 | True       |            4 |     0.74 |   0.19 |  16.60 |       452.00 |    452.00 |        0.00 | False     |        1.00 |
| mush      |   2 |       0.10 | cp2019      |          0.00 | True       |            4 |     0.74 |   0.19 |  18.89 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| mush      |   3 |       0.05 | cp2019      |          0.00 | True       |            9 |     0.74 |   0.17 |  33.58 |       452.00 |    452.00 |        0.00 | False     |        2.00 |
| mush      |   3 |       0.10 | cp2019      |         96.00 | True       |           11 |     0.76 |   0.31 |  34.61 |       832.00 |    832.00 |        0.00 | False     |        2.00 |
| mush      |   5 |       0.05 | cp2019      |        336.00 | True       |           22 |     0.73 |   0.20 |  42.39 |       452.00 |    452.00 |        0.00 | False     |        4.00 |
| mush      |   5 |       0.10 | cp2019      |        272.00 | True       |           23 |     0.87 |   0.37 |  32.18 |      3152.00 |   3152.00 |        0.00 | False     |        4.00 |
| prtu      |   2 |       0.05 | cp2019      |          0.00 | True       |            2 |     0.76 |   0.01 |   2.44 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| prtu      |   2 |       0.10 | cp2019      |          0.00 | True       |            2 |     0.76 |   0.03 |   2.35 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| prtu      |   3 |       0.05 | cp2019      |          0.00 | True       |            5 |     0.76 |   0.02 |   2.50 |         0.00 |      0.00 |        0.00 | True      |        5.00 |
| prtu      |   3 |       0.10 | cp2019      |          0.00 | True       |            7 |     0.76 |   0.04 |   1.67 |         0.00 |      0.00 |        0.00 | True      |        5.00 |
| prtu      |   5 |       0.05 | cp2019      |          9.00 | False      |           15 |     0.76 |   0.04 |   1.81 |         0.00 |      0.00 |        0.00 | True      |       14.00 |
| prtu      |   5 |       0.10 | cp2019      |         25.00 | True       |           24 |     0.79 |   0.08 |   1.80 |         0.00 |      0.00 |        0.00 | True      |       14.00 |
| soyb      |   2 |       0.05 | cp2019      |          1.00 | True       |            4 |     0.85 |   0.05 |   1.46 |         0.00 |      0.00 |        0.00 | True      |        3.00 |
| soyb      |   2 |       0.10 | cp2019      |          0.00 | True       |            3 |     0.85 |   0.00 |   1.79 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| soyb      |   3 |       0.05 | cp2019      |          0.00 | True       |           12 |     0.85 |   0.03 |   2.03 |         0.00 |      0.00 |        0.00 | True      |        5.00 |
| soyb      |   3 |       0.10 | cp2019      |          0.00 | True       |           10 |     0.85 |   0.01 |   1.99 |         0.00 |      0.00 |        0.00 | True      |        4.00 |
| soyb      |   5 |       0.05 | cp2019      |         10.00 | True       |           22 |     0.86 |   0.09 |   1.48 |         0.00 |      0.00 |        0.00 | True      |       12.00 |
| soyb      |   5 |       0.10 | cp2019      |         53.00 | True       |           17 |     0.85 |   0.04 |   3.28 |         0.00 |      0.00 |        0.00 | True      |       11.00 |
| spli      |   2 |       0.05 | cp2019      |        165.00 | True       |            2 |     0.52 |   0.00 |  24.10 |       173.00 |    173.00 |        0.00 | False     |        2.00 |
| spli      |   2 |       0.10 | cp2019      |        356.00 | True       |            2 |     0.55 |   0.00 |  24.75 |       709.00 |    709.00 |        0.00 | False     |        1.00 |
| spli      |   3 |       0.05 | cp2019      |        339.00 | True       |            5 |     0.54 |   0.00 |  40.45 |       333.00 |    333.00 |        0.00 | False     |        5.00 |
| spli      |   3 |       0.10 | cp2019      |        356.00 | True       |            4 |     0.55 |   0.00 |  41.99 |       483.00 |    483.00 |        0.00 | False     |        4.00 |
| spli      |   5 |       0.05 | cp2019      |        165.00 | False      |           11 |     0.52 |   0.00 |  87.21 |       445.00 |    445.00 |        0.00 | False     |        8.00 |
| spli      |   5 |       0.10 | cp2019      |          0.00 | False      |           12 |     0.52 |   0.00 |  48.52 |       721.00 |    721.00 |        0.00 | False     |        4.00 |
| ttt       |   2 |       0.05 | cp2019      |         52.00 | True       |            2 |     0.65 |   0.00 |   2.85 |        48.00 |     48.00 |       48.00 | True      |        3.00 |
| ttt       |   2 |       0.10 | cp2019      |        108.00 | True       |            2 |     0.63 |   0.00 |   1.88 |        96.00 |     96.00 |       96.00 | True      |        2.00 |
| ttt       |   3 |       0.05 | cp2019      |        958.00 | True       |            0 |   nan    | nan    |   2.03 |         0.00 |      0.00 |        0.00 | True      |        3.00 |
| ttt       |   3 |       0.10 | cp2019      |        958.00 | True       |            0 |   nan    | nan    |   2.01 |         0.00 |      0.00 |        0.00 | True      |        3.00 |
| ttt       |   5 |       0.05 | cp2019      |        410.00 | True       |            6 |     0.68 |   0.00 |   1.75 |         0.00 |      0.00 |        0.00 | True      |        8.00 |
| ttt       |   5 |       0.10 | cp2019      |        105.00 | True       |            8 |     0.67 |   0.00 |   2.27 |         0.00 |      0.00 |        0.00 | True      |        8.00 |
| vote      |   2 |       0.05 | cp2019      |          0.00 | False      |            3 |     0.61 |   0.00 |   1.72 |         7.00 |      7.00 |        7.00 | True      |        2.00 |
| vote      |   2 |       0.10 | cp2019      |         11.00 | True       |            2 |     0.67 |   0.15 |   1.78 |         7.00 |      7.00 |        7.00 | True      |        2.00 |
| vote      |   3 |       0.05 | cp2019      |         47.00 | True       |           21 |     0.63 |   0.00 |   1.90 |         0.00 |      0.00 |        0.00 | True      |        3.00 |
| vote      |   3 |       0.10 | cp2019      |         18.00 | True       |            5 |     0.85 |   0.35 |   1.73 |         0.00 |      0.00 |        0.00 | True      |        3.00 |
| vote      |   5 |       0.05 | cp2019      |         58.00 | True       |           17 |     0.88 |   0.47 |   2.04 |         0.00 |      0.00 |        0.00 | True      |        8.00 |
| vote      |   5 |       0.10 | cp2019      |         57.00 | True       |           18 |     0.84 |   0.32 |   2.03 |         0.00 |      0.00 |        0.00 | True      |        9.00 |
| zoo       |   2 |       0.05 | cp2019      |          0.00 | True       |            6 |     0.59 |   0.02 |   1.44 |         0.00 |      0.00 |        0.00 | True      |        2.00 |
| zoo       |   2 |       0.10 | cp2019      |          0.00 | True       |            6 |     0.59 |   0.02 |   1.44 |         0.00 |      0.00 |       -0.00 | True      |        3.00 |
| zoo       |   3 |       0.05 | cp2019      |          0.00 | True       |           18 |     0.59 |   0.08 |   1.48 |         0.00 |      0.00 |        0.00 | True      |        5.00 |
| zoo       |   3 |       0.10 | cp2019      |          0.00 | True       |           12 |     0.92 |   0.52 |   1.47 |         0.00 |      0.00 |        0.00 | True      |        4.00 |
| zoo       |   5 |       0.05 | cp2019      |          0.00 | True       |           28 |     1.00 |   0.63 |   1.56 |         0.00 |      0.00 |        0.00 | True      |       15.00 |
| zoo       |   5 |       0.10 | cp2019      |          0.00 | True       |           30 |     0.96 |   0.54 |   1.12 |         0.00 |      0.00 |        0.00 | True      |       12.00 |
| audi      |   2 |       0.10 | desc        |          0.00 | True       |           57 |     0.74 |   0.07 |   1.26 |         0.00 |     -0.19 |       -0.19 | True      |       57.00 |
| audi      |   3 |       0.10 | desc        |         23.00 | True       |          114 |     0.79 |   0.15 |   1.55 |         0.00 |     -0.24 |       -0.24 | True      |      107.00 |
| audi      |   5 |       0.10 | desc        |          0.00 | False      |          513 |     0.74 |   0.01 |   3.26 |         0.00 |     -0.28 |       -0.28 | True      |      206.00 |
| aust      |   2 |       0.10 | desc        |          0.00 | True       |            8 |     0.55 |   0.00 |   2.65 |         0.00 |     -0.04 |       -0.04 | True      |       10.00 |
| aust      |   3 |       0.10 | desc        |          0.00 | True       |           25 |     0.64 |   0.06 |   3.07 |         0.00 |     -0.07 |       -0.38 | False     |       26.00 |
| aust      |   5 |       0.10 | desc        |          0.00 | False      |          500 |     0.55 |   0.00 |   4.21 |       122.00 |    121.91 |       -0.48 | False     |       57.00 |
| hecl      |   2 |       0.10 | desc        |          0.00 | True       |            8 |     0.65 |   0.09 |   2.18 |         0.00 |     -0.05 |       -0.05 | True      |       10.00 |
| hecl      |   3 |       0.10 | desc        |         31.00 | True       |           36 |     0.52 |   0.00 |   2.43 |         0.00 |     -0.09 |       -0.36 | False     |       25.00 |
| hecl      |   5 |       0.10 | desc        |          0.00 | False      |          380 |     0.54 |   0.00 |   2.70 |         0.00 |     -0.12 |       -0.53 | False     |       55.00 |
| hepa      |   2 |       0.10 | desc        |          0.00 | True       |            8 |     0.81 |   0.12 |   1.63 |         0.00 |     -0.07 |       -0.07 | True      |        9.00 |
| hepa      |   3 |       0.10 | desc        |          0.00 | True       |           23 |     0.81 |   0.06 |   1.89 |         0.00 |     -0.15 |       -0.19 | False     |       30.00 |
| hepa      |   5 |       0.10 | desc        |          2.00 | True       |           55 |     0.81 |   0.07 |   2.18 |         0.00 |     -0.18 |       -0.44 | False     |       61.00 |
| krkp      |   2 |       0.10 | desc        |          0.00 | True       |           14 |     0.52 |   0.00 |   4.15 |         0.00 |     -0.10 |       -0.10 | True      |       14.00 |
| krkp      |   3 |       0.10 | desc        |          0.00 | True       |           31 |     0.52 |   0.00 |   4.80 |       320.00 |    319.93 |       -0.52 | False     |       16.00 |
| krkp      |   5 |       0.10 | desc        |          0.00 | True       |           36 |     0.58 |   0.02 |   6.18 |       907.00 |    906.86 |       -0.64 | False     |       52.00 |
| lymp      |   2 |       0.10 | desc        |          0.00 | True       |            9 |     0.70 |   0.18 |   2.72 |         0.00 |     -0.07 |       -0.07 | True      |       10.00 |
| lymp      |   3 |       0.10 | desc        |         22.00 | True       |           24 |     0.67 |   0.13 |   3.04 |         0.00 |     -0.12 |       -0.12 | True      |       25.00 |
| lymp      |   5 |       0.10 | desc        |          0.00 | True       |           41 |     0.70 |   0.11 |   2.15 |         0.00 |     -0.15 |       -0.32 | False     |       52.00 |
| mush      |   2 |       0.10 | desc        |          0.00 | True       |            6 |     0.74 |   0.19 |  12.01 |       840.00 |    839.97 |       -0.21 | False     |        8.00 |
| mush      |   3 |       0.10 | desc        |         96.00 | True       |           20 |     0.76 |   0.31 |  14.60 |      2112.00 |   2111.94 |       -0.29 | False     |       22.00 |
| mush      |   5 |       0.10 | desc        |        280.00 | True       |           38 |     0.87 |   0.37 |  20.31 |      2936.00 |   2935.92 |       -0.35 | False     |       45.00 |
| prtu      |   2 |       0.10 | desc        |          0.00 | True       |            2 |     0.79 |   0.17 |   2.46 |         0.00 |     -0.06 |       -0.06 | True      |        4.00 |
| prtu      |   3 |       0.10 | desc        |          0.00 | True       |            7 |     0.76 |   0.04 |   1.73 |         0.00 |     -0.09 |       -0.09 | True      |        8.00 |
| prtu      |   5 |       0.10 | desc        |         36.00 | True       |           25 |     0.75 |   0.03 |   2.10 |         0.00 |     -0.14 |       -0.14 | True      |       22.00 |
| soyb      |   2 |       0.10 | desc        |          0.00 | True       |            3 |     0.85 |   0.00 |   2.01 |         0.00 |     -0.05 |       -0.05 | True      |        5.00 |
| soyb      |   3 |       0.10 | desc        |          0.00 | True       |           14 |     0.85 |   0.01 |   1.69 |         0.00 |     -0.09 |       -0.09 | True      |       14.00 |
| soyb      |   5 |       0.10 | desc        |          0.00 | False      |          155 |     0.85 |   0.01 |   1.97 |         0.00 |     -0.13 |       -0.30 | False     |       33.00 |
| spli      |   2 |       0.10 | desc        |       3173.00 | False      |           86 |     1.00 |   1.00 |  17.43 |       324.00 |    323.99 |       -0.42 | False     |        3.00 |
| spli      |   3 |       0.10 | desc        |       3172.00 | False      |          146 |     1.00 |   0.90 |  19.95 |       686.00 |    685.99 |       -0.56 | False     |        5.00 |
| spli      |   5 |       0.10 | desc        |          4.00 | False      |          240 |     0.52 |   0.00 |  36.98 |      1181.00 |   1180.99 |       -0.67 | False     |        8.00 |
| ttt       |   2 |       0.10 | desc        |        108.00 | True       |            2 |     0.63 |   0.00 |   2.16 |        96.00 |     95.96 |       95.95 | True      |        2.00 |
| ttt       |   3 |       0.10 | desc        |          0.00 | False      |           54 |     0.65 |   0.00 |   1.11 |         0.00 |     -0.04 |       -0.04 | True      |        3.00 |
| ttt       |   5 |       0.10 | desc        |        402.00 | True       |            9 |     0.74 |   0.13 |   1.21 |       174.00 |    173.94 |       -0.34 | False     |        8.00 |
| vote      |   2 |       0.10 | desc        |         11.00 | True       |            2 |     0.67 |   0.15 |   2.71 |         7.00 |      6.98 |        6.98 | True      |        2.00 |
| vote      |   3 |       0.10 | desc        |         18.00 | True       |            5 |     0.85 |   0.35 |   1.80 |         0.00 |     -0.02 |       -0.20 | False     |        3.00 |
| vote      |   5 |       0.10 | desc        |         60.00 | True       |           19 |     0.83 |   0.32 |   1.98 |        44.00 |     43.82 |       -0.28 | False     |       44.00 |
| zoo       |   2 |       0.10 | desc        |          0.00 | True       |            7 |     0.59 |   0.02 |   1.39 |         0.00 |     -0.16 |       -0.16 | True      |       12.00 |
| zoo       |   3 |       0.10 | desc        |          0.00 | True       |           18 |     1.00 |   0.78 |   1.36 |         0.00 |     -0.17 |       -0.17 | True      |       19.00 |
| zoo       |   5 |       0.10 | desc        |          0.00 | True       |           35 |     0.95 |   0.49 |   1.17 |         0.00 |     -0.24 |       -0.26 | False     |       43.00 |

Objective cp2019, min size: 78 settings. Gradient feasible on 68 (feasible with 0 errors: 34). Gurobi proves optimality on 65 and reaches 0 errors on 44 of 61 with an error count (one-hot attributes give exact partitions). Feasible gradient solutions against Gurobi's errors: better 10, equal 24, worse 20 (of 54; 7 gradient solutions infeasible).

Objective desc, min size: 39 settings. Gradient feasible on 31 (feasible with 0 errors: 19). Gurobi proves optimality on 19 and reaches 0 errors on 26 of 39 with an error count (one-hot attributes give exact partitions). Feasible gradient solutions against Gurobi's errors: better 5, equal 16, worse 10 (of 31; 8 gradient solutions infeasible).


## E8 — Boolean matrix factorisation (reconstruction errors, cells)

grad: exact relaxation, block T1 rounding + block polish (best / median of 5 seeds). ASSO best tau. omegaps greedy (1 h), HiGHS (1 h, small matrices), Gurobi warm-started from the best of grad/ASSO+polish (15 min).

| dataset   |   k |   cells |   grad_best |   grad_median |   grad_s |   asso |   asso+polish |   greedy |   highs |   highs_opt |   grb_warm |   grb_bound |
|:----------|----:|--------:|------------:|--------------:|---------:|-------:|--------------:|---------:|--------:|------------:|-----------:|------------:|
| audi      |   2 |   31968 |        2102 |          2102 |        2 |   1974 |          1802 |     2102 |    1988 |           0 |       1769 |         168 |
| audi      |   5 |   31968 |        1478 |          1571 |        3 |   1679 |          1392 |     2102 |     nan |         nan |       1390 |           0 |
| audi      |  10 |   31968 |        1314 |          1344 |        8 |   1408 |          1129 |     2102 |     nan |         nan |       1127 |           0 |
| aust      |   2 |   81625 |       16229 |         16248 |        3 |  17639 |         16229 |    17859 |     nan |         nan |      16229 |         296 |
| aust      |   5 |   81625 |       13580 |         13740 |        8 |  15440 |         13491 |    17859 |     nan |         nan |      13491 |           0 |
| aust      |  10 |   81625 |       11177 |         11534 |       14 |  12762 |         10718 |    17859 |     nan |         nan |      10715 |           0 |
| hecl      |   2 |   28120 |        6393 |          6402 |        1 |   7258 |          6390 |     7856 |    8126 |           0 |       6390 |         210 |
| hecl      |   5 |   28120 |        5451 |          5526 |        3 |   6240 |          5470 |     7856 |     nan |         nan |       5411 |           0 |
| hecl      |  10 |   28120 |        4521 |          4627 |        6 |   5021 |          4403 |     7856 |     nan |         nan |       4366 |           0 |
| hepa      |   2 |    9316 |        2066 |          2070 |        1 |   2322 |          2072 |     2316 |    2344 |           0 |       2066 |         207 |
| hepa      |   5 |    9316 |        1643 |          1715 |        1 |   1980 |          1650 |     2316 |    2221 |           0 |       1616 |           4 |
| hepa      |  10 |    9316 |        1389 |          1421 |        1 |   1665 |          1341 |     2316 |    1986 |           0 |       1309 |           0 |
| krkp      |   2 |  233308 |       39370 |         41408 |       11 |  40760 |         38462 |    43058 |     nan |         nan |      38462 |         605 |
| krkp      |   5 |  233308 |       32951 |         33407 |       20 |  36206 |         32915 |    45262 |     nan |         nan |      32915 |           0 |
| krkp      |  10 |  233308 |       28832 |         29246 |       43 |  30658 |         26411 |    73690 |     nan |         nan |      26411 |           0 |
| lymp      |   2 |   10064 |        1801 |          1819 |        1 |   2001 |          1805 |     1836 |    1973 |           0 |       1796 |         287 |
| lymp      |   5 |   10064 |        1504 |          1523 |        1 |   1704 |          1511 |     1890 |    1932 |           0 |       1457 |           2 |
| lymp      |  10 |   10064 |        1265 |          1273 |        3 |   1386 |          1253 |     1890 |    1733 |           0 |       1187 |           0 |
| mush      |   2 |  966756 |      102684 |        109504 |       51 | 105480 |        104962 |   154756 |     nan |         nan |     102684 |           2 |
| mush      |   5 |  966756 |       78732 |         79288 |      111 |  88870 |         79748 |      nan |     nan |         nan |        nan |         nan |
| mush      |  10 |  966756 |       66459 |         67881 |      154 |  75872 |         64708 |      nan |     nan |         nan |        nan |         nan |
| prtu      |   2 |   10416 |        1925 |          1929 |        1 |   2072 |          1887 |     2125 |    2818 |           0 |       1885 |         620 |
| prtu      |   5 |   10416 |        1486 |          1574 |        2 |   1704 |          1633 |     2122 |    2270 |           0 |       1469 |           0 |
| prtu      |  10 |   10416 |        1213 |          1234 |        3 |   1216 |          1026 |     2122 |    2418 |           0 |        993 |           0 |
| soyb      |   2 |   31500 |        4947 |          4948 |        2 |   5329 |          5171 |     5434 |     nan |         nan |       4882 |         615 |
| soyb      |   5 |   31500 |        3933 |          3981 |        2 |   4316 |          3878 |     5434 |     nan |         nan |       3878 |           0 |
| soyb      |  10 |   31500 |        3277 |          3541 |        9 |   3401 |          2844 |     5434 |     nan |         nan |       2807 |           0 |
| spli      |   2 |  915530 |      185632 |        186493 |       80 | 186287 |        185674 |   190878 |     nan |         nan |     185632 |           1 |
| spli      |   5 |  915530 |      184508 |        184664 |      147 | 183619 |        183090 |      nan |     nan |         nan |        nan |         nan |
| spli      |  10 |  915530 |      182620 |        183250 |      174 | 178394 |        178394 |      nan |     nan |         nan |        nan |         nan |
| ttt       |   2 |   25866 |        8164 |          8622 |        1 |   7682 |          7671 |     8622 |     nan |         nan |       7577 |        1338 |
| ttt       |   5 |   25866 |        8164 |          8622 |        4 |   6492 |          6492 |     8622 |     nan |         nan |       6492 |           0 |
| ttt       |  10 |   25866 |        8164 |          8164 |        7 |   4640 |          4640 |     8622 |     nan |         nan |       4640 |           0 |
| vote      |   2 |   20880 |        3318 |          3318 |        1 |   3323 |          3318 |     4784 |    4256 |           0 |       3318 |         570 |
| vote      |   5 |   20880 |        2726 |          2789 |        2 |   2752 |          2730 |     4784 |     nan |         nan |       2693 |           0 |
| vote      |  10 |   20880 |        2304 |          2417 |        5 |   2044 |          1969 |     4784 |     nan |         nan |       1908 |           0 |
| zoo       |   2 |    3636 |         640 |           640 |        1 |    734 |           640 |      798 |     660 |           0 |        639 |         267 |
| zoo       |   5 |    3636 |         346 |           393 |        1 |    488 |           343 |      798 |     344 |           0 |        338 |           0 |
| zoo       |  10 |    3636 |         226 |           245 |        1 |    384 |           236 |      798 |     228 |           0 |        190 |           0 |

grad best vs asso: better 32, equal 0, worse 7 (of 39).

grad best vs asso+polish: better 12, equal 3, worse 24 (of 39).

grad best vs greedy: better 34, equal 1, worse 0 (of 35).

grad best vs highs: better 13, equal 0, worse 2 (of 15).


## E9 — scaling

Axis N (means over 3 seeds; seconds and training errors; planted_error = error of the planted model):

|       N | task   |   error grad-exact |   error omegaps-greedy |   error omegaps-highs |   secs grad-exact |   secs omegaps-greedy |   secs omegaps-highs |   planted_error |
|--------:|:-------|-------------------:|-----------------------:|----------------------:|------------------:|----------------------:|---------------------:|----------------:|
|    1000 | cl     |              113.3 |                  289.0 |                 144.3 |              30.8 |                   0.0 |                618.6 |            53.7 |
|    1000 | rl     |              114.0 |                  289.0 |                 149.0 |              31.5 |                   0.0 |                602.9 |            53.7 |
|    3000 | cl     |              307.3 |                  880.7 |                 395.7 |              31.6 |                   0.1 |                656.8 |           138.0 |
|    3000 | rl     |              246.3 |                  880.7 |                 864.3 |              33.5 |                   0.0 |                676.1 |           138.0 |
|   10000 | cl     |             1356.0 |                 3513.7 |                4690.7 |              36.8 |                   0.1 |                759.9 |           496.0 |
|   10000 | rl     |              891.7 |                 3513.7 |                4690.7 |              43.4 |                   0.1 |                668.9 |           496.0 |
|   30000 | cl     |             1516.0 |                10935.3 |               14428.0 |              51.8 |                   0.1 |               4618.6 |          1516.0 |
|   30000 | rl     |             2075.7 |                10935.3 |               14428.0 |             116.9 |                   0.1 |               7235.4 |          1516.0 |
|  100000 | cl     |            11794.0 |                35998.3 |                 nan   |             223.0 |                   0.3 |                nan   |          5011.7 |
|  100000 | rl     |            11365.0 |                35998.3 |                 nan   |             279.5 |                   0.3 |                nan   |          5011.7 |
|  300000 | cl     |            26490.7 |                98984.3 |                 nan   |             553.2 |                   0.7 |                nan   |         15109.7 |
|  300000 | rl     |            40929.7 |                98984.3 |                 nan   |             636.4 |                   0.8 |                nan   |         15109.7 |
| 1000000 | cl     |           113042.7 |               369302.7 |                 nan   |             970.9 |                   2.9 |                nan   |         49944.7 |
| 1000000 | rl     |            72454.0 |               369302.7 |                 nan   |            1124.5 |                   2.7 |                nan   |         49944.7 |

Axis m (means over 3 seeds; seconds and training errors; planted_error = error of the planted model):

|   m | task   |   error grad-exact |   error omegaps-greedy |   error omegaps-highs |   secs grad-exact |   secs omegaps-greedy |   secs omegaps-highs |   planted_error |
|----:|:-------|-------------------:|-----------------------:|----------------------:|------------------:|----------------------:|---------------------:|----------------:|
|  25 | cl     |              711.0 |                 2650.7 |                4379.0 |              43.2 |                   0.0 |                814.0 |           507.0 |
|  25 | rl     |              767.3 |                 2650.7 |                4379.0 |              46.3 |                   0.0 |                611.0 |           507.0 |
|  50 | cl     |             1356.0 |                 3513.7 |                4690.7 |              49.9 |                   0.0 |                777.1 |           496.0 |
|  50 | rl     |              891.7 |                 3513.7 |                4690.7 |              53.3 |                   0.0 |                831.4 |           496.0 |
| 100 | cl     |             1170.0 |                 3268.7 |                4849.7 |              59.9 |                   0.1 |               1375.1 |           514.0 |
| 100 | rl     |              910.0 |                 3268.7 |                4849.7 |              49.4 |                   0.1 |               1585.5 |           514.0 |
| 200 | cl     |              944.3 |                 3033.0 |                4860.7 |             114.6 |                   0.3 |               3041.6 |           501.0 |
| 200 | rl     |              944.0 |                 3033.0 |                4860.7 |             150.0 |                   0.2 |               3614.6 |           501.0 |
| 400 | cl     |             1650.3 |                 3363.7 |                4849.0 |             250.0 |                   0.3 |               5305.5 |           512.7 |
| 400 | rl     |             1664.7 |                 3363.7 |                4849.0 |             297.4 |                   0.3 |               6530.0 |           512.7 |
| 800 | cl     |             1645.3 |                 3080.0 |                4855.0 |             741.9 |                   0.7 |              10577.6 |           483.3 |
| 800 | rl     |             1907.3 |                 3080.0 |                4855.0 |             630.3 |                   0.7 |              10762.4 |           483.3 |

Axis k (means over 3 seeds; seconds and training errors; planted_error = error of the planted model):

|   k | task   |   error grad-exact |   error omegaps-greedy |   error omegaps-highs |   secs grad-exact |   secs omegaps-greedy |   secs omegaps-highs |   planted_error |
|----:|:-------|-------------------:|-----------------------:|----------------------:|------------------:|----------------------:|---------------------:|----------------:|
|   2 | cl     |             2963.7 |                 3268.7 |                4849.7 |              28.0 |                   0.1 |                874.8 |           514.0 |
|   2 | rl     |             2670.7 |                 3268.7 |                4849.7 |              13.6 |                   0.1 |                789.9 |           514.0 |
|   5 | cl     |             1170.0 |                 3268.7 |                4849.7 |              16.8 |                   0.2 |               1479.4 |           514.0 |
|   5 | rl     |              910.3 |                 3268.7 |                4849.7 |              22.2 |                   0.1 |               1431.6 |           514.0 |
|  10 | cl     |              513.0 |                 3268.7 |                4849.7 |              26.0 |                   0.2 |               2369.0 |           514.0 |
|  10 | rl     |              511.7 |                 3268.7 |                4849.7 |              32.7 |                   0.3 |               2808.2 |           514.0 |
|  20 | cl     |              509.7 |                 3268.7 |                4849.7 |              64.1 |                   0.4 |               6379.8 |           514.0 |
|  20 | rl     |              509.0 |                 3268.7 |                4849.7 |              62.6 |                   0.6 |               5443.2 |           514.0 |
|  40 | cl     |              506.0 |                 3268.7 |                4849.7 |             113.1 |                   0.8 |               8214.7 |           514.0 |
|  40 | rl     |              504.3 |                 3268.7 |                4849.7 |             108.0 |                   2.4 |               2735.1 |           514.0 |

Gradient time per epoch grows as N^0.54 along the N axis.


## E10 — stability over seeds and CV folds

5200 runs.

Test / train accuracy (%), seed_sd = mean over folds of the std over 10 seeds, fold_sd = std over folds of the seed-mean:

| dataset   | task   | method   |   test_acc |   train_acc |   seed_sd |   fold_sd |
|:----------|:-------|:---------|-----------:|------------:|----------:|----------:|
| audi      | cl     | exact    |      96.31 |       99.91 |      1.50 |      3.34 |
| audi      | cl     | wthresh  |      95.75 |       99.93 |      1.74 |      3.75 |
| audi      | rl     | exact    |      94.87 |       99.42 |      2.71 |      3.02 |
| audi      | rl     | wthresh  |      96.08 |       99.84 |      1.72 |      3.82 |
| aust      | cl     | exact    |      86.74 |       89.65 |      1.87 |      4.69 |
| aust      | cl     | wthresh  |      86.69 |       90.36 |      1.95 |      4.61 |
| aust      | rl     | exact    |      86.25 |       89.24 |      1.74 |      4.38 |
| aust      | rl     | wthresh  |      86.33 |       88.94 |      1.95 |      4.58 |
| hecl      | cl     | exact    |      77.39 |       89.66 |      4.32 |      5.07 |
| hecl      | cl     | wthresh  |      76.49 |       90.37 |      4.14 |      5.62 |
| hecl      | rl     | exact    |      76.74 |       86.93 |      4.83 |      3.86 |
| hecl      | rl     | wthresh  |      77.51 |       86.70 |      4.62 |      3.88 |
| hepa      | cl     | exact    |      77.71 |       93.76 |      5.00 |     10.82 |
| hepa      | cl     | wthresh  |      78.03 |       95.09 |      5.33 |     10.38 |
| hepa      | rl     | exact    |      78.75 |       90.88 |      6.19 |     10.16 |
| hepa      | rl     | wthresh  |      78.44 |       91.17 |      6.52 |      9.11 |
| krkp      | cl     | exact    |      95.11 |       95.33 |      1.14 |      0.82 |
| krkp      | cl     | wthresh  |      95.91 |       96.18 |      1.14 |      0.93 |
| krkp      | rl     | exact    |      94.82 |       94.99 |      0.99 |      0.97 |
| krkp      | rl     | wthresh  |      94.45 |       94.63 |      1.83 |      1.09 |
| lymp      | cl     | exact    |      78.89 |       91.83 |      5.48 |      8.03 |
| lymp      | cl     | wthresh  |      77.59 |       93.57 |      4.93 |      8.35 |
| lymp      | rl     | exact    |      78.28 |       90.20 |      6.77 |      7.51 |
| lymp      | rl     | wthresh  |      75.38 |       88.19 |      8.80 |      7.30 |
| mush      | cl     | exact    |      97.68 |       97.71 |      0.50 |      0.56 |
| mush      | cl     | wthresh  |      98.01 |       98.06 |      0.46 |      0.55 |
| mush      | rl     | exact    |      97.78 |       97.83 |      0.82 |      0.67 |
| mush      | rl     | wthresh  |      97.31 |       97.38 |      1.38 |      0.56 |
| prtu      | cl     | exact    |      82.23 |       87.04 |      2.64 |      4.39 |
| prtu      | cl     | wthresh  |      82.12 |       87.12 |      2.93 |      3.20 |
| prtu      | rl     | exact    |      81.16 |       86.30 |      3.59 |      5.13 |
| prtu      | rl     | wthresh  |      82.32 |       86.31 |      3.37 |      4.49 |
| soyb      | cl     | exact    |      94.03 |       95.52 |      2.54 |      1.77 |
| soyb      | cl     | wthresh  |      93.89 |       95.63 |      2.31 |      2.35 |
| soyb      | rl     | exact    |      91.00 |       92.13 |      3.85 |      1.39 |
| soyb      | rl     | wthresh  |      92.13 |       93.58 |      3.97 |      2.02 |
| spli      | cl     | exact    |      80.39 |       80.91 |      4.25 |      2.46 |
| spli      | cl     | wthresh  |      74.95 |       75.48 |      7.60 |      3.65 |
| spli      | rl     | exact    |      79.16 |       79.79 |      9.76 |      1.76 |
| spli      | rl     | wthresh  |      80.72 |       81.29 |     11.95 |      3.37 |
| ttt       | cl     | exact    |      77.08 |       78.25 |      5.92 |      2.34 |
| ttt       | cl     | wthresh  |      75.06 |       76.29 |      6.73 |      2.21 |
| ttt       | rl     | exact    |      72.41 |       72.74 |      5.88 |      2.36 |
| ttt       | rl     | wthresh  |      69.33 |       69.88 |      4.52 |      2.01 |
| vote      | cl     | exact    |      94.02 |       95.74 |      1.25 |      3.77 |
| vote      | cl     | wthresh  |      93.81 |       95.24 |      1.33 |      3.68 |
| vote      | rl     | exact    |      94.97 |       96.24 |      1.43 |      2.92 |
| vote      | rl     | wthresh  |      94.86 |       96.01 |      1.86 |      2.93 |
| zoo       | cl     | exact    |      98.90 |      100.00 |      0.32 |      3.48 |
| zoo       | cl     | wthresh  |      99.00 |      100.00 |      0.00 |      3.16 |
| zoo       | rl     | exact    |      99.00 |      100.00 |      0.00 |      3.16 |
| zoo       | rl     | wthresh  |      99.00 |      100.00 |      0.00 |      3.16 |

Averages over datasets:

| task   | method   |   test_acc |   train_acc |   seed_sd |   fold_sd |
|:-------|:---------|-----------:|------------:|----------:|----------:|
| cl     | exact    |      87.42 |       91.95 |      2.82 |      3.96 |
| cl     | wthresh  |      86.72 |       91.79 |      3.12 |      4.03 |
| rl     | exact    |      86.55 |       90.51 |      3.74 |      3.64 |
| rl     | wthresh  |      86.45 |       90.30 |      4.04 |      3.72 |


## E4T — why alpha-gates beat DNFs on balanced m-of-n concepts

## E4 theory — lower bound, best DNF found on the exact distribution, and E4's learned DNFs

delta = probability of disagreeing with the m-of-n target (uniform inputs). LB: Proposition 2 with k = 20; UB: best 20-term DNF found by search on the full cube; E4: best learned DNF (min over k of the mean test error), converted to delta as (err - eta)/(1 - 2 eta).

| n | m | C(n,m) | P(f=1) | LB (k=20) | best DNF found (k=20) | E4 DNF, eta=0 | E4 alpha-gate, eta=0 |
| --: | --: | --: | --: | --: | --: | --: | --: |
| 6 | 1 | 6 | 0.984 | 0.0000 | 0.0000 | 0.0164 | 0.0166 |
| 6 | 2 | 15 | 0.891 | 0.0000 | 0.0000 | 0.0955 | 0.0323 |
| 6 | 3 | 20 | 0.656 | 0.0000 | 0.0000 | 0.0290 | 0.0000 |
| 6 | 4 | 15 | 0.344 | 0.0000 | 0.0000 | 0.0249 | 0.0000 |
| 6 | 5 | 6 | 0.109 | 0.0000 | 0.0000 | 0.0006 | 0.0000 |
| 6 | 6 | 1 | 0.016 | 0.0000 | 0.0000 | 0.0000 | 0.0127 |
| 10 | 1 | 10 | 0.999 | 0.0000 | 0.0000 | 0.0010 | 0.0010 |
| 10 | 2 | 45 | 0.989 | 0.0027 | 0.0059 | 0.0097 | 0.0104 |
| 10 | 3 | 120 | 0.945 | 0.0122 | 0.0195 | 0.0546 | 0.0000 |
| 10 | 4 | 210 | 0.828 | 0.0265 | 0.0742 | 0.1094 | 0.0000 |
| 10 | 5 | 252 | 0.623 | 0.0378 | 0.1133 | 0.1440 | 0.0000 |
| 10 | 6 | 210 | 0.377 | 0.0371 | 0.1074 | 0.1361 | 0.0000 |
| 10 | 7 | 120 | 0.172 | 0.0244 | 0.0557 | 0.0895 | 0.0000 |
| 10 | 8 | 45 | 0.055 | 0.0081 | 0.0127 | 0.0407 | 0.0086 |
| 10 | 9 | 10 | 0.011 | 0.0000 | 0.0000 | 0.0100 | 0.0114 |
| 10 | 10 | 1 | 0.001 | 0.0000 | 0.0000 | 0.0012 | 0.0016 |
| 14 | 1 | 14 | 1.000 | 0.0000 | 0.0000 | 0.0001 | 0.0001 |
| 14 | 2 | 91 | 0.999 | 0.0003 | 0.0009 | 0.0012 | 0.0013 |
| 14 | 3 | 364 | 0.994 | 0.0017 | 0.0065 | 0.0083 | 0.0092 |
| 14 | 4 | 1001 | 0.971 | 0.0054 | 0.0287 | 0.0310 | 0.0043 |
| 14 | 5 | 2002 | 0.910 | 0.0121 | 0.0607 | 0.0938 | 0.0000 |
| 14 | 6 | 3003 | 0.788 | 0.0202 | 0.1183 | 0.1461 | 0.0000 |
| 14 | 7 | 3432 | 0.605 | 0.0260 | 0.1666 | 0.1883 | 0.0000 |
| 14 | 8 | 3003 | 0.395 | 0.0260 | 0.1604 | 0.1876 | 0.0229 |
| 14 | 9 | 2002 | 0.212 | 0.0202 | 0.1085 | 0.1296 | 0.0000 |
| 14 | 10 | 1001 | 0.090 | 0.0120 | 0.0533 | 0.0700 | 0.0000 |
| 14 | 11 | 364 | 0.029 | 0.0052 | 0.0175 | 0.0295 | 0.0198 |
| 14 | 12 | 91 | 0.006 | 0.0014 | 0.0032 | 0.0084 | 0.0088 |
| 14 | 13 | 14 | 0.001 | 0.0000 | 0.0000 | 0.0011 | 0.0011 |
| 14 | 14 | 1 | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |



## E5B — predictive checklists and Logic of Hypotheses

Mean test accuracy (%), 10-fold CV:

| dataset   |   checklist |   loh5 |   loh64 |   grad-exact-cl-soft |   grad-exact-cl |   grad-exact-rl |   ripper |
|:----------|------------:|-------:|--------:|---------------------:|----------------:|----------------:|---------:|
| audi      |        93.9 |   88.5 |    81.0 |                 93.0 |            97.2 |            95.4 |     95.3 |
| aust      |        85.3 |   84.8 |    84.7 |                 81.9 |            87.3 |            85.3 |     85.8 |
| hecl      |        79.4 |   78.1 |    76.0 |                 81.1 |            78.4 |            75.7 |     80.5 |
| hepa      |        79.6 |   83.3 |    81.1 |                 83.3 |            78.2 |            81.2 |     74.5 |
| krkp      |        90.6 |   94.7 |    95.9 |                 94.9 |            97.0 |            96.4 |     98.6 |
| lymp      |        77.1 |   74.3 |    75.7 |                 85.8 |            78.4 |            79.0 |     78.5 |
| mush      |        99.4 |   97.7 |    98.2 |                100.0 |            98.5 |            99.0 |    100.0 |
| prtu      |        79.5 |   79.5 |    81.6 |                 81.0 |            81.3 |            82.8 |     81.9 |
| soyb      |        95.4 |   92.5 |    95.7 |                 93.2 |            95.4 |            95.4 |     94.8 |
| spli      |        85.3 |   59.9 |    59.2 |                 91.9 |            83.8 |            92.8 |     95.4 |
| ttt       |        76.5 |   75.8 |    93.6 |                 82.3 |            81.5 |            81.1 |     99.8 |
| vote      |        92.0 |   94.3 |    94.3 |                 94.0 |            94.1 |            94.7 |     94.7 |
| zoo       |        97.0 |   99.0 |    99.0 |                 99.0 |            99.0 |            99.0 |     97.0 |
| mean      |        87.0 |   84.8 |    85.8 |                 89.3 |            88.5 |            89.1 |     90.5 |

One alpha-gate (gradient, k = 1, the same model class as a checklist) against the checklist MIP: mean 88.02 vs 87.00; better on 8, worse on 5 of 13 datasets.

Checklist MIP proved optimal (gap 0) on 33 of 125 folds.


## E6B — DL8.5 over mined and over gradient-learned itemsets (hybrid)

| method             |   train_acc |   test_acc |
|:-------------------|------------:|-----------:|
| dl85-d2            |       88.21 |      84.70 |
| dl85-d2-pairs      |       91.51 |      87.57 |
| dl85-d2-mined3     |       92.09 |      88.17 |
| pdt2-grad          |       90.26 |      85.88 |
| dl85-d2-grad       |       92.80 |      87.27 |
| dl85-d2-grad-pairs |       92.87 |      87.69 |
| pdt3-grad          |       92.45 |      87.82 |
| dl85-d3            |       92.54 |      88.14 |
| dl85-d3-grad       |       95.60 |      89.15 |

Gradient itemsets used as node tests by DL8.5 (of all internal nodes): dl85-d2-grad: 75%, dl85-d2-grad-pairs: 77%, dl85-d3-grad: 57%


## E7B — augmented Lagrangian and feasibility repair (min-size clustering)

Best of 5 seeds per setting; feasible = every cluster covers at least the minimum size:

| objective   |   k | method                  |   settings |   feasible |   mean_errors_feasible |
|:------------|----:|:------------------------|-----------:|-----------:|-----------------------:|
| cp2019      |   2 | exact-auglag            |         26 |         26 |                   27.1 |
| cp2019      |   2 | exact-lagrangian        |         26 |         24 |                   30.2 |
| cp2019      |   2 | exact-lagrangian+repair |         26 |         26 |                   28.4 |
| cp2019      |   3 | exact-auglag            |         26 |         26 |                   61.2 |
| cp2019      |   3 | exact-lagrangian        |         26 |         23 |                  130.6 |
| cp2019      |   3 | exact-lagrangian+repair |         26 |         26 |                   61.3 |
| cp2019      |   5 | exact-auglag            |         26 |         26 |                  133.9 |
| cp2019      |   5 | exact-lagrangian        |         26 |         21 |                   79.4 |
| cp2019      |   5 | exact-lagrangian+repair |         26 |         26 |                   87.7 |
| desc        |   2 | exact-auglag            |         13 |         13 |                   37.3 |
| desc        |   2 | exact-lagrangian        |         13 |         12 |                    9.9 |
| desc        |   2 | exact-lagrangian+repair |         13 |         13 |                   34.7 |
| desc        |   3 | exact-auglag            |         13 |         13 |                   91.5 |
| desc        |   3 | exact-lagrangian        |         13 |         11 |                   17.3 |
| desc        |   3 | exact-lagrangian+repair |         13 |         13 |                   66.2 |
| desc        |   5 | exact-auglag            |         13 |         13 |                  184.2 |
| desc        |   5 | exact-lagrangian        |         13 |          8 |                   97.5 |
| desc        |   5 | exact-lagrangian+repair |         13 |         13 |                  112.5 |

Augmented Lagrangian (feasible) against Gurobi errors: better 20, equal 35, worse 45 of 100.


## E9B — train with K > 5 patterns, prune back to 5

final_over_planted: training error of the final 5-pattern model / error of the planted model (1 = as good as the truth); recovered: planted terms found exactly (of 5). K = 5 is the direct run.

|       N | task   |   K |   runs |   final_over_planted |   recovered |    secs |
|--------:|:-------|----:|-------:|---------------------:|------------:|--------:|
|    1000 | cl     |   5 |      3 |                 1.76 |        4.33 |    5.58 |
|    1000 | cl     |  10 |      3 |                 1.00 |        5.00 |    3.38 |
|    1000 | cl     |  20 |      3 |                 1.00 |        5.00 |    4.54 |
|    1000 | rl     |   5 |      3 |                 2.14 |        4.00 |    6.42 |
|    1000 | rl     |  10 |      3 |                 1.00 |        5.00 |    4.16 |
|    1000 | rl     |  20 |      3 |                 1.00 |        5.00 |    6.22 |
|    3000 | cl     |   5 |      3 |                 2.24 |        4.00 |    4.64 |
|    3000 | cl     |  10 |      3 |                 1.00 |        5.00 |    3.56 |
|    3000 | cl     |  20 |      3 |                 1.00 |        5.00 |    5.70 |
|    3000 | rl     |   5 |      3 |                 1.74 |        4.33 |    6.53 |
|    3000 | rl     |  10 |      3 |                 1.00 |        5.00 |    5.67 |
|    3000 | rl     |  20 |      3 |                 1.00 |        5.00 |    9.83 |
|   10000 | cl     |   5 |      3 |                 2.34 |        4.00 |   13.07 |
|   10000 | cl     |  10 |      3 |                 1.00 |        5.00 |   13.83 |
|   10000 | cl     |  20 |      3 |                 1.00 |        5.00 |   24.45 |
|   10000 | rl     |   5 |      3 |                 1.00 |        5.00 |    9.70 |
|   10000 | rl     |  10 |      3 |                 1.31 |        4.67 |   10.83 |
|   10000 | rl     |  20 |      3 |                 1.00 |        5.00 |   19.89 |
|   30000 | cl     |   5 |      3 |                 1.00 |        5.00 |   24.24 |
|   30000 | cl     |  10 |      3 |                 1.00 |        5.00 |   37.23 |
|   30000 | cl     |  20 |      3 |                 1.00 |        5.00 |   67.48 |
|   30000 | rl     |   5 |      3 |                 1.36 |        4.67 |   27.16 |
|   30000 | rl     |  10 |      3 |                 1.00 |        5.00 |   43.71 |
|   30000 | rl     |  20 |      3 |                 1.00 |        5.00 |  156.61 |
|  100000 | cl     |   5 |      3 |                 2.35 |        4.00 |  102.50 |
|  100000 | cl     |  10 |      3 |                 1.00 |        5.00 |  178.83 |
|  100000 | cl     |  20 |      3 |                 1.00 |        5.00 |  378.95 |
|  100000 | rl     |   5 |      3 |                 2.27 |        4.00 |   92.93 |
|  100000 | rl     |  10 |      3 |                 1.00 |        5.00 |  138.69 |
|  100000 | rl     |  20 |      3 |                 1.00 |        5.00 |  278.24 |
|  300000 | cl     |   5 |      3 |                 1.75 |        4.33 |  234.20 |
|  300000 | cl     |  10 |      3 |                 1.00 |        5.00 |  400.58 |
|  300000 | cl     |  20 |      3 |                 1.00 |        5.00 |  790.11 |
|  300000 | rl     |   5 |      3 |                 1.75 |        4.33 |  482.12 |
|  300000 | rl     |  10 |      3 |                 1.00 |        5.00 |  726.15 |
|  300000 | rl     |  20 |      3 |                 1.00 |        5.00 | 1437.16 |
| 1000000 | cl     |   5 |      3 |                 2.26 |        4.00 | 1216.99 |
| 1000000 | cl     |  10 |      3 |                 1.00 |        5.00 | 1842.72 |
| 1000000 | cl     |  20 |      3 |                 1.00 |        5.00 | 2559.46 |
| 1000000 | rl     |   5 |      3 |                 1.00 |        5.00 | 1512.43 |
| 1000000 | rl     |  10 |      3 |                 1.00 |        5.00 | 2073.64 |
| 1000000 | rl     |  20 |      3 |                 1.00 |        5.00 | 2973.75 |


## E11 — is the relaxation needed? The same rounding and local search from cheaper starts

Best of 10 seeds per circuit (65 circuits); % training error averaged over circuits; le_grad1000: circuits where the start does at least as well as the full gradient start. polished = 1-flip polish (E2 pipeline); plus = then swap/permutation moves. Time-matched random: as many random restarts as fit in the time of the 10 gradient runs.

| start                |   circuits |   mean_pct_polished |   mean_pct_plus |   le_grad1000_polished |   le_grad1000_plus |   total_s |
|:---------------------|-----------:|--------------------:|----------------:|-----------------------:|-------------------:|----------:|
| grad1000             |         65 |                6.40 |            6.07 |                  65.00 |                 65 |     47.29 |
| grad100              |         65 |                6.51 |            5.96 |                  44.00 |                 47 |     15.76 |
| grad10               |         65 |                7.90 |            6.79 |                  25.00 |                 32 |     24.72 |
| init                 |         65 |                8.93 |            7.69 |                  14.00 |                 24 |     10.64 |
| random               |         65 |                7.83 |            7.06 |                  20.00 |                 23 |      0.44 |
| random, time-matched |         65 |              nan    |            5.57 |                 nan    |                 41 |    nan    |

Large datasets (krkp, mush, spli): random start + polish 5.83 % vs gradient 4.10 % mean training error.


## E13 — swap/permutation moves and iterated local search (150 s per run)

| tag          |    n |   grad_polished |   grad_plus |   grad_ils |   random_ils |   grad_e2 |   highs |   gurobi | gurobi_opt   |
|:-------------|-----:|----------------:|------------:|-----------:|-------------:|----------:|--------:|---------:|:-------------|
| audi_cl      |  216 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |
| audi_cl_soft |  216 |               4 |           2 |          0 |            0 |         2 |       0 |        0 | True         |
| audi_pdt     |  216 |               3 |           3 |          0 |            1 |         2 |       0 |        0 | True         |
| audi_rl      |  216 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |
| audi_rl_soft |  216 |               3 |           2 |          0 |            0 |         2 |       0 |        0 | True         |
| aust_cl      |  653 |              61 |          59 |         45 |           45 |        59 |      72 |       45 | False        |
| aust_cl_soft |  653 |              58 |          49 |         49 |           22 |        47 |      47 |       30 | False        |
| aust_pdt     |  653 |              67 |          67 |         63 |           63 |        67 |      71 |       66 | False        |
| aust_rl      |  653 |              61 |          61 |         44 |           45 |        61 |      85 |       46 | False        |
| aust_rl_soft |  653 |              66 |          60 |         60 |           20 |        52 |     106 |       41 | False        |
| hecl_cl      |  296 |              28 |          26 |         22 |           22 |        27 |      32 |       22 | False        |
| hecl_cl_soft |  296 |              21 |          21 |          2 |            1 |        19 |      14 |        4 | False        |
| hecl_pdt     |  296 |              44 |          44 |         39 |           39 |        40 |      44 |       39 | False        |
| hecl_rl      |  296 |              29 |          29 |         22 |           22 |        28 |      39 |       30 | False        |
| hecl_rl_soft |  296 |              22 |          17 |          3 |            1 |        17 |      35 |        2 | False        |
| hepa_cl      |  137 |               7 |           7 |          2 |            2 |         5 |       6 |        4 | False        |
| hepa_cl_soft |  137 |               7 |           7 |          0 |            0 |         6 |       0 |        0 | True         |
| hepa_pdt     |  137 |              12 |          12 |          5 |            5 |        12 |       6 |        5 | False        |
| hepa_rl      |  137 |               9 |           9 |          0 |            0 |         7 |       0 |        0 | True         |
| hepa_rl_soft |  137 |               9 |           9 |          0 |            0 |         7 |       0 |        0 | True         |
| krkp_cl      | 3196 |              71 |          71 |         71 |           71 |        71 |     125 |      137 | False        |
| krkp_cl_soft | 3196 |              98 |          45 |         45 |           74 |        84 |     145 |      108 | False        |
| krkp_pdt     | 3196 |             175 |         175 |        106 |          106 |       106 |     743 |      664 | False        |
| krkp_rl      | 3196 |             115 |          71 |         28 |           28 |       110 |     190 |     1012 | False        |
| krkp_rl_soft | 3196 |             171 |         115 |        115 |           13 |        75 |     459 |      552 | False        |
| lymp_cl      |  148 |              10 |           7 |          6 |            6 |         7 |       6 |        6 | False        |
| lymp_cl_soft |  148 |               5 |           5 |          0 |            0 |         4 |       0 |        0 | True         |
| lymp_pdt     |  148 |              16 |          16 |         16 |           16 |        16 |      16 |       17 | False        |
| lymp_rl      |  148 |               9 |           9 |          6 |            6 |         9 |      11 |        6 | False        |
| lymp_rl_soft |  148 |               6 |           6 |          0 |            0 |         2 |       0 |        0 | True         |
| mush_cl      | 8124 |               0 |           0 |          0 |           32 |         0 |    3916 |     2104 | False        |
| mush_cl_soft | 8124 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |
| mush_pdt     | 8124 |             396 |         348 |        136 |          136 |       200 |    3916 |     3916 | False        |
| mush_rl      | 8124 |              80 |          40 |          0 |            0 |        80 |    4207 |     3696 | False        |
| mush_rl_soft | 8124 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |
| prtu_cl      |  336 |              40 |          40 |         34 |           34 |        38 |      34 |       34 | False        |
| prtu_cl_soft |  336 |              44 |          41 |         26 |           26 |        38 |      32 |       29 | False        |
| prtu_pdt     |  336 |              51 |          51 |         43 |           43 |        47 |      45 |       43 | True         |
| prtu_rl      |  336 |              38 |          38 |         34 |           33 |        38 |      36 |       36 | False        |
| prtu_rl_soft |  336 |              45 |          45 |         24 |           24 |        45 |      39 |       26 | False        |
| soyb_cl      |  630 |              20 |          20 |         16 |           16 |        16 |      16 |       16 | False        |
| soyb_cl_soft |  630 |              19 |          13 |          7 |            7 |        19 |       6 |        5 | True         |
| soyb_pdt     |  630 |              55 |          40 |         38 |           38 |        43 |      38 |       40 | False        |
| soyb_rl      |  630 |              16 |          16 |         16 |           16 |        16 |      21 |       16 | False        |
| soyb_rl_soft |  630 |              14 |          13 |          6 |            4 |        11 |       9 |        7 | False        |
| spli_cl      | 3190 |             512 |         492 |        492 |          492 |       500 |    1535 |     1541 | False        |
| spli_cl_soft | 3190 |             143 |         135 |        135 |           99 |       143 |    1650 |      559 | False        |
| spli_pdt     | 3190 |             172 |         171 |        157 |          157 |       172 |    1655 |      947 | False        |
| spli_rl      | 3190 |             172 |         144 |        137 |          114 |       117 |    1655 |     1153 | False        |
| spli_rl_soft | 3190 |             145 |         134 |        134 |           71 |        81 |     491 |     1473 | False        |
| ttt_cl       |  958 |             156 |         156 |         92 |           92 |       156 |      92 |       92 | False        |
| ttt_cl_soft  |  958 |             166 |         166 |         92 |           92 |       165 |     164 |      112 | False        |
| ttt_pdt      |  958 |             278 |         246 |        217 |          217 |       245 |     244 |      249 | False        |
| ttt_rl       |  958 |             155 |         155 |         92 |           92 |       154 |     168 |      187 | False        |
| ttt_rl_soft  |  958 |             164 |         164 |         13 |           60 |       164 |     181 |       97 | False        |
| vote_cl      |  435 |              13 |          13 |          7 |            7 |        12 |       8 |        7 | False        |
| vote_cl_soft |  435 |              10 |           9 |          0 |            0 |         7 |       0 |        0 | True         |
| vote_pdt     |  435 |              15 |          15 |         11 |           11 |        12 |      11 |       11 | False        |
| vote_rl      |  435 |              12 |          12 |          6 |            6 |         9 |       7 |        6 | False        |
| vote_rl_soft |  435 |              10 |          10 |          0 |            0 |         9 |       0 |        0 | True         |
| zoo_cl       |  101 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |
| zoo_cl_soft  |  101 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |
| zoo_pdt      |  101 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |
| zoo_rl       |  101 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |
| zoo_rl_soft  |  101 |               0 |           0 |          0 |            0 |         0 |       0 |        0 | True         |

- ILS from grad start vs grad_e2: better 45, equal 15, worse 5 (of 65)
- ILS from grad start vs mip_best: better 23, equal 36, worse 6 (of 65)
- ILS from grad start vs gurobi: better 28, equal 31, worse 6 (of 65)
- ILS from random start vs grad_e2: better 50, equal 14, worse 1 (of 65)
- ILS from random start vs mip_best: better 27, equal 33, worse 5 (of 65)
- ILS from random start vs gurobi: better 31, equal 30, worse 4 (of 65)
- N < 3000: gradient start vs random start (ILS, best of 10): better 3, equal 41, worse 6
- N >= 3000: gradient start vs random start (ILS, best of 10): better 2, equal 9, worse 4
- Circuits with a Gurobi-proved optimum: ILS (either start) reaches it on 20 of 21


## E14 — alpha-gates in concept learning vs rule lists

Means over datasets (5 seeds x 10 folds each). frac_and_gates: share of active alpha-gates with alpha = #items (plain itemsets); rows_by_partial_match: share of training rows decided by a gate that fires with some selected item absent.

| task   | variant        |   train_acc |   test_acc |   literals |   frac_and_gates |   rows_by_partial_match |
|:-------|:---------------|------------:|-----------:|-----------:|-----------------:|------------------------:|
| cl     | hard           |       92.02 |      87.23 |      20.77 |           nan    |                  nan    |
| cl     | soft           |       93.80 |      88.69 |      71.10 |             0.01 |                    0.50 |
| cl     | soft_from_hard |       93.50 |      88.38 |      23.16 |             0.64 |                    0.24 |
| rl     | hard           |       90.25 |      86.22 |      15.07 |           nan    |                  nan    |
| rl     | soft           |       91.87 |      87.46 |      48.92 |             0.02 |                    0.75 |
| rl     | soft_from_hard |       92.65 |      87.73 |      18.17 |             0.57 |                    0.25 |

cl: alpha-gates warm-started from the itemset model lower the training error by 1.47 points and change the test error by -1.14 points (test better on 8, worse on 3 of 13 datasets).

rl: alpha-gates warm-started from the itemset model lower the training error by 2.40 points and change the test error by -1.50 points (test better on 9, worse on 3 of 13 datasets).


## BOUNDS — MIP lower bounds, local certificates and an imposed decomposition bound

Why Gurobi's and HiGHS's bounds stay at 0: the LP relaxation of every formulation reaches 0 errors with fractional selections (cl, k >= 2: every A, S and cover variable at 1/2 satisfies the linking constraints, a positive row reaches output 1 through two half-covered patterns, a negative row stays at 0), and cuts do not close this, so the bound rises only through branching.

Gurobi runs of E2 and E3 (classification circuits): final bound < 1 error on 95 of 130, >= 1 on 35.

Local certificates around the E3 gradient model (Gurobi, Hamming ball, 5 min): certified = no better model within the radius (proved); improved = the MIP found a better model inside the ball.

|   radius |   circuits |   certified |   improved |   timeout |   median_s |
|---------:|-----------:|------------:|-----------:|----------:|-----------:|
|        5 |         65 |          10 |         42 |        36 |        300 |
|       20 |         65 |           9 |         42 |        51 |        300 |

Decomposition bound (blocks of 40 similar rows, each solved to optimality or its bound kept), imposed as objective >= LB on a Gurobi MIP warm-started from the E3 gradient model (5 min). lb_dup: conflicting-duplicates bound; warm_loss: training errors of the warm start; obj/bound: this run; e3grb_obj/e3grb_bound: the E3 Gurobi warm run without the imposed bound (10 min); best_known: best of E2 gradient, HiGHS and Gurobi.

| tag          |   lb_dup |   lb_dec |   blocks_proved |   n_blocks |   warm_loss |   obj |   bound |   e3grb_obj |   e3grb_bound |   best_known | proved_optimal   |   runtime |
|:-------------|---------:|---------:|----------------:|-----------:|------------:|------:|--------:|------------:|--------------:|-------------:|:-----------------|----------:|
| audi_cl      |      0.0 |      0.0 |               6 |          6 |         0.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       0.1 |
| audi_rl      |      0.0 |      0.0 |               6 |          6 |         1.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |      17.3 |
| audi_pdt     |      0.0 |      0.0 |               6 |          6 |         3.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |      38.4 |
| audi_cl_soft |      0.0 |      0.0 |               6 |          6 |         3.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       0.4 |
| audi_rl_soft |      0.0 |      0.0 |               6 |          6 |         2.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       1.7 |
| aust_cl      |      0.0 |      0.0 |              17 |         17 |        62.0 |  55.0 |     0.0 |        50.0 |           0.0 |         45.0 | False            |     300.3 |
| aust_rl      |      0.0 |      0.0 |              17 |         17 |        61.0 |  57.0 |     0.0 |        55.0 |           0.0 |         46.0 | False            |     300.2 |
| aust_pdt     |      0.0 |      0.0 |              15 |         17 |        67.0 |  63.0 |     0.0 |        63.0 |           0.0 |         66.0 | False            |     300.1 |
| aust_cl_soft |      0.0 |      0.0 |              17 |         17 |        61.0 |  51.0 |     0.0 |        43.0 |           0.0 |         30.0 | False            |     300.1 |
| aust_rl_soft |      0.0 |      0.0 |              17 |         17 |        64.0 |  49.0 |     0.0 |        45.0 |           0.0 |         41.0 | False            |     300.1 |
| hecl_cl      |      0.0 |      0.0 |               8 |          8 |        29.0 |  24.0 |     0.0 |        23.0 |           0.0 |         22.0 | False            |     301.6 |
| hecl_rl      |      0.0 |      0.0 |               8 |          8 |        29.0 |  23.0 |     0.0 |        23.0 |           0.0 |         28.0 | False            |     300.1 |
| hecl_pdt     |      0.0 |      0.0 |               6 |          8 |        44.0 |  39.0 |     0.0 |        39.0 |           0.0 |         39.0 | False            |     300.2 |
| hecl_cl_soft |      0.0 |      0.0 |               8 |          8 |        21.0 |   5.0 |     0.0 |         5.0 |           0.0 |          4.0 | False            |     300.0 |
| hecl_rl_soft |      0.0 |      0.0 |               8 |          8 |        23.0 |   5.0 |     0.0 |         3.0 |           0.0 |          2.0 | False            |     300.1 |
| hepa_rl      |      0.0 |      0.0 |               4 |          4 |        10.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |      54.6 |
| hepa_cl      |      0.0 |      0.0 |               4 |          4 |         7.0 |   4.0 |     0.0 |         3.0 |           0.0 |          4.0 | False            |     300.0 |
| hepa_cl_soft |      0.0 |      0.0 |               4 |          4 |         7.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       1.7 |
| hepa_rl_soft |      0.0 |      0.0 |               4 |          4 |         9.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       1.4 |
| hepa_pdt     |      0.0 |      0.0 |               4 |          4 |        12.0 |   7.0 |     0.2 |         7.0 |           0.6 |          5.0 | False            |     300.0 |
| lymp_cl      |      0.0 |      0.0 |               4 |          4 |        10.0 |   6.0 |     0.0 |         6.0 |           0.0 |          6.0 | False            |     300.1 |
| lymp_rl      |      0.0 |      0.0 |               4 |          4 |        13.0 |   8.0 |     0.0 |         8.0 |           0.0 |          6.0 | False            |     300.0 |
| lymp_cl_soft |      0.0 |      0.0 |               4 |          4 |         4.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       1.4 |
| lymp_rl_soft |      0.0 |      0.0 |               4 |          4 |         7.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |      14.7 |
| lymp_pdt     |      0.0 |      0.0 |               4 |          4 |        16.0 |  16.0 |     0.0 |        16.0 |           0.1 |         16.0 | False            |     300.0 |
| prtu_cl      |     15.0 |     15.0 |               9 |          9 |        41.0 |  34.0 |    15.0 |        34.0 |          15.0 |         34.0 | False            |     300.0 |
| prtu_rl      |     15.0 |     15.0 |               9 |          9 |        38.0 |  34.0 |    15.0 |        35.0 |          15.0 |         34.0 | False            |     300.0 |
| prtu_pdt     |     15.0 |     17.0 |               9 |          9 |        53.0 |  43.0 |    20.3 |        43.0 |          43.0 |         43.0 | False            |     300.1 |
| prtu_cl_soft |     15.0 |     15.0 |               9 |          9 |        42.0 |  29.0 |    15.0 |        27.0 |          15.0 |         29.0 | False            |     300.1 |
| prtu_rl_soft |     15.0 |     15.0 |               9 |          9 |        48.0 |  30.0 |    15.0 |        32.0 |          15.0 |         26.0 | False            |     300.0 |
| soyb_cl      |      2.0 |      2.0 |              16 |         16 |        21.0 |  16.0 |     2.0 |        16.0 |           2.0 |         16.0 | False            |     300.1 |
| soyb_rl      |      2.0 |      2.0 |              16 |         16 |        26.0 |  16.0 |     2.0 |        16.0 |           2.0 |         16.0 | False            |     300.1 |
| soyb_pdt     |      2.0 |      8.0 |              16 |         16 |        67.0 |  38.0 |     8.0 |        41.0 |           2.0 |         38.0 | False            |     301.5 |
| soyb_cl_soft |      2.0 |      2.0 |              16 |         16 |        18.0 |   6.0 |     2.0 |         6.0 |           2.0 |          5.0 | False            |     300.1 |
| soyb_rl_soft |      2.0 |      2.0 |              16 |         16 |        30.0 |   8.0 |     2.0 |         7.0 |           2.0 |          7.0 | False            |     300.3 |
| ttt_cl       |      0.0 |      0.0 |              24 |         24 |       156.0 |  92.0 |     0.0 |        92.0 |           0.0 |         92.0 | False            |     300.1 |
| ttt_rl       |      0.0 |      0.0 |              24 |         24 |       252.0 | 252.0 |     0.0 |       252.0 |           0.0 |        154.0 | False            |     300.1 |
| ttt_pdt      |      0.0 |      0.0 |              24 |         24 |       278.0 | 228.0 |     0.0 |       228.0 |           0.0 |        244.0 | False            |     300.1 |
| ttt_cl_soft  |      0.0 |      0.0 |              24 |         24 |       187.0 | 133.0 |     0.0 |       133.0 |           0.0 |        112.0 | False            |     300.0 |
| ttt_rl_soft  |      0.0 |      0.0 |              24 |         24 |       164.0 | 162.0 |     0.0 |       151.0 |           0.0 |         97.0 | False            |     300.3 |
| vote_cl      |      0.0 |      0.0 |              11 |         11 |        12.0 |   7.0 |     0.0 |         7.0 |           0.0 |          7.0 | False            |     300.1 |
| vote_rl      |      0.0 |      0.0 |              11 |         11 |        12.0 |   6.0 |     0.0 |         6.0 |           0.0 |          6.0 | False            |     300.2 |
| vote_cl_soft |      0.0 |      0.0 |              11 |         11 |        10.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |      13.1 |
| vote_pdt     |      0.0 |      0.0 |              11 |         11 |        15.0 |  11.0 |     0.0 |        11.0 |           0.6 |         11.0 | False            |     300.1 |
| zoo_cl       |      0.0 |      0.0 |               3 |          3 |         0.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       0.0 |
| zoo_rl       |      0.0 |      0.0 |               3 |          3 |         0.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       0.0 |
| zoo_pdt      |      0.0 |      0.0 |               3 |          3 |         0.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       0.0 |
| zoo_cl_soft  |      0.0 |      0.0 |               3 |          3 |         0.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       0.0 |
| zoo_rl_soft  |      0.0 |      0.0 |               3 |          3 |         0.0 |   0.0 |     0.0 |         0.0 |           0.0 |          0.0 | True             |       0.0 |
| vote_rl_soft |      0.0 |      0.0 |              11 |         11 |        11.0 |   1.0 |     0.0 |         0.0 |           0.0 |          0.0 | False            |     300.1 |

LB > 0 on 10 of 50 circuits (above the duplicates bound on 2). Gurobi proved optimality on 16, all with 0 errors (0 with errors > 0), so the imposed bound proved no non-trivial optimum. Final bound higher than in the E3 run on 1, lower on 2.

Cutoff test (cold Gurobi MIP, 20 min, objective cutoff = best known - 1, on the small-data circuits not proved optimal with best known > 0; best known = min over E2 gradient, E13 ILS, HiGHS and Gurobi): proved no better model on 0, found a better one on 1, undecided on 30 of 31 (no feasible solution below the cutoff found on 30).

| tag          |   best_known |   obj |   bound | proved_optimal   |   runtime |
|:-------------|-------------:|------:|--------:|:-----------------|----------:|
| hecl_rl_soft |          1.0 |   0.0 |     0.0 | True             |     821.6 |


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
