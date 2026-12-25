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
