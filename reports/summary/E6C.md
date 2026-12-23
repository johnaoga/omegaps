## E6c — what the hybrid trees owe to the gradient itemsets

DL8.5 depth 3 over the items plus: grad = E6b gradient itemsets (|G| per fold); ig3/ig10-topG = the |G| mined 2-3 itemsets with the highest information gain at support >= 3 % / 10 %; random-G = |G| random itemsets of the same sizes; mined3-all = all mined itemsets (10 %, top 2000).

Test accuracy (%)

| dataset   |   items |   grad |   ig3-topG |   ig10-topG |   random-G |   mined3-all |
|:----------|--------:|-------:|-----------:|------------:|-----------:|-------------:|
| audi      |    94.8 |   94   |       94.4 |        94.4 |       93.4 |         93.5 |
| aust      |    87.6 |   86.2 |       85.8 |        85.8 |       86.8 |         85.3 |
| hecl      |    79.4 |   78.8 |       81.2 |        79.8 |       78.8 |         77.8 |
| hepa      |    75.2 |   79   |       79.6 |        78.1 |       75.2 |         83.2 |
| krkp      |    93.8 |   98.4 |       94.6 |        95.2 |       93.8 |         96.9 |
| lymp      |    81.1 |   78.3 |       87.2 |        87.2 |       81.8 |         85.8 |
| mush      |    99.9 |  100   |       99.9 |        99.9 |       99.9 |        100   |
| prtu      |    85.1 |   82.2 |       85.4 |        86.3 |       82.7 |         81.2 |
| soyb      |    94.8 |   95.7 |       94.6 |        95.6 |       94.8 |         96.3 |
| spli      |    92.9 |   95.5 |       93.3 |        96.3 |       92.9 |         96.2 |
| ttt       |    69.7 |   80   |       79.6 |        75.2 |       74.6 |         77.2 |
| vote      |    94.5 |   94.3 |       95.4 |        95.4 |       94.7 |         94   |
| zoo       |    97   |   97   |       97   |        97   |       97   |         97   |

Mean: items 88.14, grad 89.18, ig3-topG 89.85, ig10-topG 89.70, random-G 88.20, mined3-all 89.59

Train accuracy (%)

| dataset   |   items |   grad |   ig3-topG |   ig10-topG |   random-G |   mined3-all |
|:----------|--------:|-------:|-----------:|------------:|-----------:|-------------:|
| audi      |    97.8 |  100   |       99.4 |        99.4 |       98.3 |         99.8 |
| aust      |    88.9 |   92.4 |       89.5 |        89.5 |       89   |         91.1 |
| hecl      |    86.5 |   91.7 |       89.8 |        89.5 |       87.2 |         92   |
| hepa      |    93.4 |   98   |       96.2 |        96.2 |       93.9 |         99.4 |
| krkp      |    93.8 |   98.6 |       94.9 |        95.2 |       93.8 |         97   |
| lymp      |    92.3 |   96.3 |       94.4 |        94.4 |       92.7 |         97   |
| mush      |    99.9 |  100   |       99.9 |        99.9 |       99.9 |        100   |
| prtu      |    86.4 |   89.7 |       88.3 |        88.3 |       87   |         90.2 |
| soyb      |    95.4 |   96.9 |       95.9 |        95.7 |       95.4 |         96.8 |
| spli      |    93   |   95.8 |       93.4 |        96.3 |       93   |         96.3 |
| ttt       |    78.3 |   85.2 |       84.8 |        80.1 |       79   |         82.4 |
| vote      |    97.3 |   98.2 |       98   |        98   |       97.6 |         98.8 |
| zoo       |   100   |  100   |      100   |       100   |      100   |        100   |

Literals in node tests (mean)

| dataset   |   items |   grad |   ig3-topG |   ig10-topG |   random-G |   mined3-all |
|:----------|--------:|-------:|-----------:|------------:|-----------:|-------------:|
| audi      |     6.1 |   60.9 |       10.4 |        10.4 |       18.2 |         13.5 |
| aust      |     7   |   41.1 |       10.5 |        10.5 |        8.5 |         15   |
| hecl      |     6.3 |   36.3 |       13.2 |        12.4 |       15.9 |         17.7 |
| hepa      |     6.8 |   34   |       12.8 |        13.1 |       10.4 |         18.6 |
| krkp      |     6.9 |   37.3 |       12.2 |        11   |       10.3 |         14.8 |
| lymp      |     6.9 |   26.5 |       11.1 |        11.1 |        9.7 |         14.7 |
| mush      |     6   |   10.7 |        6   |         6   |        6   |          9   |
| prtu      |     6.1 |   31.6 |       13.7 |        13.8 |       11.9 |         20.3 |
| soyb      |     7   |   22   |       11.6 |         9   |        7.5 |         11.6 |
| spli      |     6.9 |   13.8 |        7.9 |        10.8 |        6.9 |         11.8 |
| ttt       |     6.9 |   13.1 |       13.5 |        10   |        9   |         11   |
| vote      |     5.9 |   12.7 |        9.2 |         9.2 |        9.2 |         13.6 |
| zoo       |     4.9 |    4.9 |        4.9 |         4.9 |        4.9 |          4.9 |

- grad vs ig3-topG: -0.67 points over datasets (wins 6, losses 6, Wilcoxon p = 0.622); over 130 folds p = 0.851
- grad vs ig10-topG: -0.52 points over datasets (wins 6, losses 6, Wilcoxon p = 0.677); over 130 folds p = 0.893
- grad vs random-G: +0.98 points over datasets (wins 7, losses 5, Wilcoxon p = 0.266); over 130 folds p = 0.001
- grad vs mined3-all: -0.41 points over datasets (wins 7, losses 4, Wilcoxon p = 0.700); over 130 folds p = 0.945
- grad vs items: +1.04 points over datasets (wins 6, losses 6, Wilcoxon p = 0.622); over 130 folds p = 0.011

DL8.5 timeouts: 87 runs ({'mined3-all': 87})
