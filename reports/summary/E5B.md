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
