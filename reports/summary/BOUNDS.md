## BOUNDS — MIP lower bounds, local certificates and an imposed decomposition bound

Why Gurobi's and HiGHS's bounds stay at 0: the LP relaxation of every formulation reaches 0 errors with fractional selections (cl, k >= 2: every A, S and cover variable at 1/2 satisfies the linking constraints, a positive row reaches output 1 through two half-covered patterns, a negative row stays at 0), and cuts do not close this, so the bound rises only through branching.

Gurobi runs of E2 and E3 (classification circuits): final bound < 1 error on 95 of 130, >= 1 on 35.

Local certificates around the E3 gradient model (Gurobi, Hamming ball, 5 min): certified = no better model within the radius (proved); improved = the MIP found a better model inside the ball.

|   radius |   circuits |   certified |   improved |   timeout |   median_s |
|---------:|-----------:|------------:|-----------:|----------:|-----------:|
|        5 |         11 |           1 |         10 |         7 |        300 |
|       20 |         10 |           1 |          9 |         5 |        164 |
