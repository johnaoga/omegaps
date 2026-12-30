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
