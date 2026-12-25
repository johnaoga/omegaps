## E6d — positioning experiments: learned tests for optimal trees

### 1-2. FRINGE and MMRFS at the budget |G|

Test accuracy (%), mean over folds:

| dataset   |   items-d3 |   grad-d3 |   fringe-dl85 |   fringe-cart |   fringe-orig |   mmrfs |   ig3-topG-d3 |   random-G-d3 |
|:----------|-----------:|----------:|--------------:|--------------:|--------------:|--------:|--------------:|--------------:|
| audi      |       94.8 |      94.0 |          95.3 |          95.3 |          94.9 |    94.4 |          94.4 |          93.4 |
| aust      |       87.6 |      86.2 |          85.2 |          86.5 |          82.0 |    85.3 |          85.8 |          86.8 |
| hecl      |       79.4 |      78.8 |          78.4 |          77.7 |          75.7 |    78.1 |          81.2 |          78.8 |
| hepa      |       75.2 |      79.0 |          78.2 |          77.4 |          75.9 |    81.0 |          79.6 |          75.2 |
| krkp      |       93.8 |      98.4 |          95.4 |          93.8 |          99.4 |    96.0 |          94.6 |          93.8 |
| lymp      |       81.1 |      78.3 |          81.1 |          79.8 |          83.1 |    90.5 |          87.2 |          81.8 |
| mush      |       99.9 |     100.0 |         100.0 |         100.0 |         100.0 |    99.9 |          99.9 |          99.9 |
| prtu      |       85.1 |      82.2 |          84.5 |          84.5 |          78.6 |    83.3 |          85.4 |          82.7 |
| soyb      |       94.8 |      95.7 |          95.9 |          95.2 |          94.1 |    94.4 |          94.6 |          94.8 |
| spli      |       92.9 |      95.5 |          93.3 |          92.9 |          94.5 |    96.2 |          93.3 |          92.9 |
| ttt       |       69.7 |      80.0 |          73.7 |          77.0 |          94.1 |    79.6 |          79.6 |          74.6 |
| vote      |       94.5 |      94.3 |          94.0 |          93.3 |          92.9 |    95.0 |          95.4 |          94.7 |
| zoo       |       97.0 |      97.0 |          97.0 |          97.0 |         100.0 |    97.0 |          97.0 |          97.0 |

Mean: items-d3 88.14, grad-d3 89.18, fringe-dl85 88.62, fringe-cart 88.51, fringe-orig 89.63, mmrfs 90.07, ig3-topG-d3 89.85, random-G-d3 88.20

Extra features (mean): items-d3 0.0, grad-d3 37.2, fringe-dl85 9.8, fringe-cart 27.5, fringe-orig 27.5, mmrfs 31.5, ig3-topG-d3 37.2, random-G-d3 37.2
Literals in node tests (mean): items-d3 6.4, grad-d3 26.5, fringe-dl85 11.9, fringe-cart 9.3, fringe-orig 58.5, mmrfs 11.9, ig3-topG-d3 10.5, random-G-d3 9.9

- grad-d3 vs fringe-dl85: +0.56 points over 13 datasets (better on 7, worse on 4, Wilcoxon p = 0.465); over 130 folds p = 0.010
- grad-d3 vs fringe-cart: +0.67 points over 13 datasets (better on 7, worse on 4, Wilcoxon p = 0.278); over 130 folds p = 0.072
- grad-d3 vs fringe-orig: -0.45 points over 13 datasets (better on 7, worse on 5, Wilcoxon p = 0.622); over 130 folds p = 0.912
- grad-d3 vs mmrfs: -0.89 points over 13 datasets (better on 6, worse on 6, Wilcoxon p = 0.733); over 130 folds p = 0.870
- grad-d3 vs ig3-topG-d3: -0.67 points over 13 datasets (better on 6, worse on 6, Wilcoxon p = 0.622); over 130 folds p = 0.851
- grad-d3 vs items-d3: +1.04 points over 13 datasets (better on 6, worse on 6, Wilcoxon p = 0.622); over 130 folds p = 0.011
- FRINGE rounds (mean): fringe-cart 3.3, fringe-dl85 5.0, fringe-orig 3.3
- MMRFS support theta* (median over folds): 0.100 (range 0.013-0.100); itemsets selected / budget: 4089 / 4830

### 3. The guarantee at depth 5

Test accuracy (%), mean over folds:

| dataset   |   items-d3 |   grad-d3 |   items-d5 |   grad-d5 |   grad-d5-ub |
|:----------|-----------:|----------:|-----------:|----------:|-------------:|
| audi      |       94.8 |      94.0 |       97.2 |      93.0 |         93.0 |
| aust      |       87.6 |      86.2 |       83.5 |      84.4 |         84.4 |
| hecl      |       79.4 |      78.8 |       74.7 |      77.0 |         77.0 |
| hepa      |       75.2 |      79.0 |       76.1 |      71.6 |         71.6 |
| krkp      |       93.8 |      98.4 |       96.9 |      99.3 |         99.3 |
| lymp      |       81.1 |      78.3 |       79.1 |      78.3 |         78.3 |
| mush      |       99.9 |     100.0 |      100.0 |     100.0 |        100.0 |
| prtu      |       85.1 |      82.2 |       82.1 |      80.6 |         80.6 |
| soyb      |       94.8 |      95.7 |       94.3 |      94.1 |         94.1 |
| spli      |       92.9 |      95.5 |       81.9 |      84.0 |         82.9 |
| ttt       |       69.7 |      80.0 |       86.0 |      97.9 |         97.9 |
| vote      |       94.5 |      94.3 |       89.5 |      91.5 |         91.5 |
| zoo       |       97.0 |      97.0 |       97.0 |      97.0 |         97.0 |

Mean: items-d3 88.14, grad-d3 89.18, items-d5 87.56, grad-d5 88.37, grad-d5-ub 88.29

Literals (mean): items-d3 6.4, grad-d3 26.5, items-d5 23.3, grad-d5 54.3, grad-d5-ub 56.0

- grad-d5 vs items-d5: +0.81 points over 13 datasets (better on 7, worse on 5, Wilcoxon p = 0.569); over 130 folds p = 0.154
- grad-d5: tree found on 130 of 130 folds (20 timeouts); training errors <= best k = 5 circuit on 122 of 130, higher on 8 (all timeouts: True); mean training errors tree 37.5 vs circuit 55.3
- grad-d5-ub: tree found on 122 of 130 folds (20 timeouts); training errors <= best k = 5 circuit on 122 of 122, higher on 0; mean training errors tree 11.1 vs circuit 44.2

### 4. m-of-n columns (alpha-gates of the soft circuits)

Test accuracy (%), mean over folds:

| dataset   |   items-d3 |   grad-d3 |   mofn-d3 |   grad-mofn-d3 |   grad-mofn-d5-ub |
|:----------|-----------:|----------:|----------:|---------------:|------------------:|
| audi      |       94.8 |      94.0 |      93.4 |           97.2 |              93.9 |
| aust      |       87.6 |      86.2 |      86.2 |           85.5 |              81.2 |
| hecl      |       79.4 |      78.8 |      81.8 |           80.8 |              79.1 |
| hepa      |       75.2 |      79.0 |      81.2 |           84.6 |              80.4 |
| krkp      |       93.8 |      98.4 |      96.3 |           98.7 |              99.3 |
| lymp      |       81.1 |      78.3 |      83.9 |           81.1 |              81.7 |
| mush      |       99.9 |     100.0 |     100.0 |          100.0 |             100.0 |
| prtu      |       85.1 |      82.2 |      81.6 |           79.5 |              80.3 |
| soyb      |       94.8 |      95.7 |      95.2 |           95.2 |              93.7 |
| spli      |       92.9 |      95.5 |      91.5 |           95.6 |             nan   |
| ttt       |       69.7 |      80.0 |      86.6 |           87.3 |              97.3 |
| vote      |       94.5 |      94.3 |      93.8 |           94.5 |              91.0 |
| zoo       |       97.0 |      97.0 |      97.0 |           97.0 |              97.0 |

Mean: items-d3 88.14, grad-d3 89.18, mofn-d3 89.89, grad-mofn-d3 90.54, grad-mofn-d5-ub 89.58

m-of-n columns (mean): items-d3 nan, grad-d3 nan, mofn-d3 27.9, grad-mofn-d3 27.7, grad-mofn-d5-ub 27.7
m-of-n tests per tree (mean): items-d3 nan, grad-d3 nan, mofn-d3 3.5, grad-mofn-d3 2.2, grad-mofn-d5-ub 4.5
Literals (mean): items-d3 6.4, grad-d3 26.5, mofn-d3 70.6, grad-mofn-d3 61.1, grad-mofn-d5-ub 129.8

- grad-mofn-d3 vs grad-d3: +1.36 points over 13 datasets (better on 8, worse on 3, Wilcoxon p = 0.147); over 130 folds p = 0.009
- mofn-d3 vs items-d3: +1.75 points over 13 datasets (better on 7, worse on 5, Wilcoxon p = 0.424); over 130 folds p = 0.026
- grad-mofn-d3 vs ig3-topG-d3: +0.69 points over 13 datasets (better on 7, worse on 5, Wilcoxon p = 0.569); over 130 folds p = 0.048
- mofn-d3 vs ig3-topG-d3: +0.04 points over 13 datasets (better on 7, worse on 5, Wilcoxon p = 0.850); over 130 folds p = 0.574
- grad-mofn-d5-ub: tree found on 120 of 130 folds; training errors <= best circuit (itemset or alpha) on 120 of 120

### 5. Minimum leaf support

Test accuracy (%), mean over folds:

| dataset   |   items-d3 |   items-d3-ms5 |   items-d3-ms10 |   grad-d3 |   grad-d3-ms5 |   grad-d3-ms10 |
|:----------|-----------:|---------------:|----------------:|----------:|--------------:|---------------:|
| audi      |       94.8 |           95.3 |            96.2 |      94.0 |          94.4 |           94.8 |
| aust      |       87.6 |           87.6 |            87.9 |      86.2 |          85.9 |           85.8 |
| hecl      |       79.4 |           78.7 |            81.2 |      78.8 |          79.1 |           75.4 |
| hepa      |       75.2 |           78.2 |            77.4 |      79.0 |          80.3 |           74.5 |
| krkp      |       93.8 |           93.8 |            93.8 |      98.4 |          98.4 |           98.4 |
| lymp      |       81.1 |           85.8 |            83.1 |      78.3 |          75.7 |           77.1 |
| mush      |       99.9 |           99.9 |            99.9 |     100.0 |         100.0 |          100.0 |
| prtu      |       85.1 |           85.4 |            85.7 |      82.2 |          80.7 |           81.3 |
| soyb      |       94.8 |           94.3 |            94.6 |      95.7 |          95.1 |           94.9 |
| spli      |       92.9 |           92.9 |            92.9 |      95.5 |          95.6 |           95.6 |
| ttt       |       69.7 |           69.7 |            69.7 |      80.0 |          80.0 |           80.0 |
| vote      |       94.5 |           94.0 |            94.7 |      94.3 |          95.4 |           95.4 |
| zoo       |       97.0 |           97.0 |            97.0 |      97.0 |          97.0 |           97.0 |

Mean: items-d3 88.14, items-d3-ms5 88.67, items-d3-ms10 88.79, grad-d3 89.18, grad-d3-ms5 89.05, grad-d3-ms10 88.48


hepa, lymp, prtu:

| dataset   |   items-d3 |   items-d3-ms5 |   items-d3-ms10 |   grad-d3 |   grad-d3-ms5 |   grad-d3-ms10 |
|:----------|-----------:|---------------:|----------------:|----------:|--------------:|---------------:|
| hepa      |       75.2 |           78.2 |            77.4 |      79.0 |          80.3 |           74.5 |
| lymp      |       81.1 |           85.8 |            83.1 |      78.3 |          75.7 |           77.1 |
| prtu      |       85.1 |           85.4 |            85.7 |      82.2 |          80.7 |           81.3 |

- grad-d3-ms5 vs grad-d3: -0.13 points over 13 datasets (better on 5, worse on 4, Wilcoxon p = 0.910); over 130 folds p = 0.919
- grad-d3-ms10 vs grad-d3: -0.70 points over 13 datasets (better on 3, worse on 6, Wilcoxon p = 0.203); over 130 folds p = 0.100

### 6-7. Circuit error as an upper bound; duplicate columns

| config        |   folds |   found |   timeouts |   median_s |   mean_s |   median_lattice |   test_acc |   removed_dup |   redundant_tests |
|:--------------|--------:|--------:|-----------:|-----------:|---------:|-----------------:|-----------:|--------------:|------------------:|
| items-d4      |     130 |     130 |         10 |        0.7 |    141.7 |           8030.5 |       89.2 |         nan   |               0.0 |
| grad-d4       |     130 |     130 |         10 |        1.0 |    154.8 |          11577.5 |       89.7 |         nan   |               0.0 |
| grad-d4-ub    |     130 |     130 |         10 |        1.3 |    159.6 |          11577.5 |       89.7 |         nan   |               0.0 |
| grad-d4-dedup |     130 |     130 |         10 |        1.0 |    156.3 |          11019.0 |       89.7 |          10.8 |               0.0 |
| items-d5      |     130 |     130 |         10 |        1.6 |    171.2 |          45902.5 |       87.6 |         nan   |               0.0 |
| grad-d5       |     130 |     130 |         20 |        3.2 |    332.0 |          75417.0 |       88.4 |         nan   |               0.0 |
| grad-d5-ub    |     130 |     122 |         20 |        3.2 |    341.2 |          75417.0 |       88.6 |         nan   |               0.0 |

- Timeouts (1,800 s): grad-d4 spli 10, grad-d4-dedup spli 10, grad-d4-ub spli 10, grad-d5 aust 10, grad-d5 spli 10, grad-d5-ub aust 10, grad-d5-ub spli 10, items-d4 spli 10, items-d5 spli 10
- grad-d4-ub / grad-d4 fit time: median ratio 1.00, faster on 10, slower on 39 of 130 folds
- grad-d5-ub / grad-d5 fit time: median ratio 1.00, faster on 8, slower on 13 of 130 folds
- grad-d4-dedup / grad-d4 fit time: median ratio 0.99, faster on 45, slower on 32 of 130 folds
- Tests implied by an ancestor, per config (sum over folds): grad-d3 0 of 830, grad-d4 0 of 1689, grad-d5 0 of 2773, grad-mofn-d3 0 of 825, mmrfs 0 of 838
