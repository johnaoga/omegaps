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
