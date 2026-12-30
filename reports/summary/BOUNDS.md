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
