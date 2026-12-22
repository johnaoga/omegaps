# Gradient learning of pattern-set circuits without a rounding gap — experiment report

Every experiment of the plan (E0–E10) was run again on the CECI clusters (lemaitre4 and manneback), whatever its earlier status. This report gives each experiment's question, setup, results and findings. The numbers come from the tables in [`summary/`](summary/). Those tables are a snapshot made by `relax/analysis/summarize.py` on 22 Dec 2026 (see [Reproduce](#reproduce)).

## Status

| # | Question | Runs | Status | Main finding |
| --- | --- | --- | --- | --- |
| E0 | Are the closed forms exact, and does the evaluator match omegaps? | 360 models + brute force | Done | Largest error 5.8e-15; 360 of 360 models match `omegaps eval`; T1 rounding never ends above F(θ) in 1,950 runs |
| E1 | How large is each relaxation's rounding gap? | 1,950 + 390 hybrid | Done | T1 rounding never ends above F(θ). Rounding the exact relaxation at 0.5 still loses on 12 of 390 runs, by up to 36 points. After polishing, exact and weighted-threshold are equally often best (23 of 39) |
| E2 | How far is gradient + polish from the MIP? | 2,600 gradient runs, 65 HiGHS, 65 Gurobi | Gurobi 38 of 65 | Beats or ties HiGHS (1 h) on 38 of 65 circuits. Beats or ties Gurobi (20 min) on 14 of 38: wins on large data, loses on small data |
| E3 | Does a gradient warm start help the MIP? | 65 × (cold, warm, lb1, lb2) HiGHS, 65 Gurobi | Gurobi pending | HiGHS warm better than cold on 32 of 65, worse on 8. HiGHS rarely improves the gradient model it was given |
| E4 | When do m-of-n gates pay off? | 2,700 | Done | For 0.25 < m/n < 0.75 the α-gate is 8–10 test-error points better than the best DNF. At the extremes they tie |
| E5 | Rule sets and lists against baselines | 1,170 baseline folds + 1,300 α-gate + 5,200 (E10) runs + 130 omegaps CV runs | Done | Gradient circuits 88.5–89.3 % mean test accuracy; RIPPER 90.5, BRS 90.0, CART-5 89.7, RL-Net 88.4, CORELS 86.9, DR-Net 86.6 |
| E6 | Itemset trees against DL8.5 and CART | 1,170 folds + omegaps CV | Done | Depth-2 itemset trees beat optimal depth-2 DL8.5 trees (train 90.3 vs 88.2, test 85.9 vs 84.7). DL8.5 on item pairs is better still (91.5 / 87.6) |
| E7 | Exactly-one clustering with a minimum size | 117 settings × 5 seeds + 117 Gurobi | Done | The CP 2019 objective is degenerate; a minimum size fixes it. Gurobi proves optima on small data and is better there; the gradient wins only where Gurobi times out (krkp, mush, spli) |
| E8 | Boolean matrix factorisation | 39 settings | Gurobi pending | Gradient beats ASSO on 32 of 39 and omegaps greedy on 34 of 35, but ASSO + polish beats it on 24 of 39 |
| E9 | Scaling | 108 settings | Done (HiGHS: no result at N = 100k in 8 h) | Gradient time per epoch grows as N^0.54. 10⁶ rows train in 16–19 min. HiGHS cannot cope at N ≥ 30k |
| E10 | Stability over seeds and folds | 5,200 | Done | Exact beats weighted threshold on test accuracy (cl 87.4 vs 86.7; rl 86.6 vs 86.5), with lower seed variance |

**Still running** when this snapshot was taken:
- The Gurobi queue (two workers; the WLS academic license allows two sessions): E2 cold at 38 of 65, then E8 warm (39) and E3 warm (65).

The progress table (`summary/progress.md`) lists runs found against runs planned for every component. Rerun the summary script once the queue ends.

## Setup common to all experiments

- **Data**: the 13 CP4IM datasets: audi, aust, hecl, hepa, krkp, lymp, mush, prtu, soyb, spli, ttt, vote, zoo.
- **Circuits**: concept learning `cl` (k = 5 terms), rule lists `rl` (k = 5), depth-2 itemset trees `pdt`, and their m-of-n versions `cl-soft` / `rl-soft` (α-gates).
- **Gradient pipeline**: exact multilinear relaxation F(θ) = E[L(W)], Adam for 1,000 epochs, T1 sequential rounding (never raises F), then a 1-flip polish (soft gates: item flip and α ± 1 jointly).
- **Initialisation**: prototype initialisation unless stated.
- **α-gates**: the Poisson-binomial is computed by DFT when m·(M+2) > 400. It agrees with the recursion to 1e-14.
- **Solvers**: HiGHS through omegaps (`--solver mip`). Gurobi 13 through `relax/omegaps_relax/mip_grb.py`, run by a 2-worker file queue because of the license limit.
- **Baselines**:
  - wittgenstein RIPPER;
  - CORELS (pycorels built from source);
  - imodels BRS and GreedyRuleList;
  - sklearn CART;
  - DR-Net and RL-Net (authors' code);
  - pydl8.5 0.1.8.
- **CV**: 10-fold, using the same omegaps folds for every method.

---

## E0 — exactness and evaluator agreement

**Question.** Do the closed-form relaxations equal the brute-force expectation? Does the Python evaluator agree with `omegaps eval`?

**Results.**
- The largest |closed form − brute force| is **5.77e-15**, over all task variants and the DFT path of α-gates.
- **360 of 360** random models (bmf, cc, cl, cl-soft, pdt, rl, rl-soft) give the same error in Python and in `omegaps eval`.
- Across the 1,950 E1 runs, T1 rounding ended above F(θ) **0** times, as T1 guarantees.
- The Rust test suite passes (`cargo test --release --features mip`).

**Finding.** The relaxation and its rounding guarantee hold numerically. Every later comparison uses one evaluator.

## E1 — rounding gap of each relaxation

**Question.** How much does each relaxation lose when its relaxed solution is turned into a Boolean model?

**Setup.** 13 datasets × {cl, rl, pdt} × 5 relaxations (exact, naive propagation, Gödel, weighted threshold, straight-through) × 10 seeds = 1,950 runs. "Own round" is each method's natural rounding (threshold 0.5); "T1" is sequential rounding on the exact F; "polished" is after the 1-flip local search.

Mean % training error over runs:

| task | method | relaxed | own round | runs that lost | max loss (pts) | T1 round | polished |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cl | exact | 8.73 | 8.71 | 1 / 130 | 0.02 | 8.52 | 8.29 |
| cl | naive | 8.73 | 8.71 | 1 / 130 | 0.02 | 8.52 | 8.31 |
| cl | wthresh | 10.50 | 11.04 | 64 / 130 | 7.92 | 9.80 | **8.27** |
| cl | godel | 23.26 | 23.20 | 1 / 130 | 0.08 | 15.92 | 13.96 |
| cl | ste | 49.56 | 49.56 | 0 | 0 | 15.60 | 12.21 |
| rl | exact | 11.58 | 12.33 | 6 / 130 | 30.11 | 10.91 | 9.61 |
| rl | naive | 13.84 | 13.87 | 15 / 130 | 0.71 | 12.92 | 10.02 |
| rl | wthresh | 12.25 | 12.97 | 61 / 130 | 7.08 | 12.00 | **9.58** |
| rl | godel | 17.24 | 19.34 | 35 / 130 | 17.43 | 12.46 | 11.06 |
| rl | ste | 31.48 | 31.48 | 0 | 0 | 15.87 | 12.53 |
| pdt | exact | 14.49 | 15.46 | 5 / 130 | 35.91 | 14.15 | 13.44 |
| pdt | naive | 16.22 | 16.98 | 6 / 130 | 35.91 | 15.82 | 13.76 |
| pdt | wthresh | 15.72 | 16.52 | 39 / 130 | 32.16 | 14.22 | **12.72** |
| pdt | godel | 16.73 | 17.45 | 23 / 130 | 13.41 | 14.22 | 13.03 |
| pdt | ste | 32.01 | 32.01 | 0 | 0 | 19.86 | 15.28 |

Instances (of 39) where a method reaches the best polished error, ties counted for each: exact 23, weighted threshold 23, naive 18, Gödel 10, straight-through 6.

Two-phase hybrid (weighted threshold, then exact), with the same seeds, against exact alone: better on 23 instances, worse on 12. Mean polished error falls from 8.29 to 8.08 (cl), 9.61 to 9.24 (rl) and 13.44 to 13.28 (pdt).

**Findings.**
1. **The guarantee lies in the rounding, not in the relaxation alone.** With T1 rounding the exact relaxation never loses. Rounding it at 0.5 still loses on 12 of 390 runs, by up to 30 (rl) and 36 (pdt) points. The weighted threshold loses at its own rounding in 41 % of runs, but less per run (max 8 points for cl and rl).
2. The exact relaxation has the lowest relaxed and T1-rounded error of the five on every task (tied with naive propagation for cl, where the two coincide).
3. **After polishing the advantage mostly disappears.** Weighted threshold ties or slightly beats exact (8.27 vs 8.29 cl, 9.58 vs 9.61 rl, 12.72 vs 13.44 pdt). The 1-flip polish repairs most rounding damage.
4. Gödel and straight-through are clearly worse, even after polishing.
5. The hybrid is the best variant overall: the weighted threshold explores and the exact relaxation then removes its rounding gap.

## E2 — gradient + polish against the MIP

**Question.** On the full data, how close is the best gradient model (over seeds and inits) to what a MIP solver finds?

**Setup.**
- Gradient: 65 circuits (13 datasets × cl, rl, pdt, cl-soft, rl-soft) × 4 initialisations (uniform U(0, 0.15); prototype with item scales 0.1, 0.3, 0.5) × 10 seeds = 2,600 runs.
- HiGHS: omegaps, 1 h, 4 threads.
- Gurobi: cold start, 20 min, 16 threads (38 of 65 done).

**Results** (training errors; full table in `summary/E2.md` and `summary/e2_gradient_vs_mip.csv`):
- **Against HiGHS 1 h:** the gradient's best model is at least as good on **38 of 65** circuits and strictly better on **26**. By circuit (≤ / <): cl 9/6, rl 10/8, pdt 7/5, cl-soft 5/2, rl-soft 7/5.
- HiGHS proves optimality on 19 circuits. The gradient finds that optimum on 9 of them.
- **Against Gurobi 20 min (38 circuits so far):** the gradient is at least as good on 14 and strictly better on 10.
  - Gurobi proves 13 optima, all of them 0-error ones except prtu pdt (43).
  - Gurobi beats HiGHS on 20 of the 38 circuits and ties on 14.
- **Where each method wins:**

  | dataset, circuit | gradient | HiGHS 1 h | Gurobi 20 min |
  | --- | ---: | ---: | ---: |
  | mush cl | **0** | 3916 | 2104 |
  | mush rl | **80** | 4207 | 3696 |
  | krkp rl | **110** | 190 | 1012 |
  | krkp pdt | **106** | 743 | 664 |
  | aust cl | 59 | 72 | **45** |
  | hecl cl-soft | 19 | 14 | **4** |
  | hecl rl-soft | 17 | 35 | **2** |
  | hepa rl | 7 | **0** | **0** |

- **Initialisation:** the best prototype run beats the best uniform run on 42 circuits, ties on 14, and loses on 9.

**Findings.**
1. **On large data the gradient gives the best models.** On krkp (3,196 rows), mush (8,124) and spli (3,190), both MIP solvers stall far from the gradient solution.
2. **On small data Gurobi wins.** For aust, hecl, hepa and lymp, a 20-minute Gurobi solve finds clearly better models, especially for α-gates (hecl rl-soft: 2 vs 17). The gradient is a local method; 40 restarts do not find these optima.
3. **MIP lower bounds are useless here.** Gurobi's lower bounds are 0 on almost every instance (big-M formulations), so it proves optimality only when it reaches 0 errors.
4. Prototype initialisation is the better default.

## E3 — does a gradient warm start help the MIP?

**Question.** Does starting a MIP solver from the gradient model help, and does local branching around it?

**Setup.** For each of the 65 circuits, the best of 5 gradient seeds is given to HiGHS in four configurations:
- cold: the E2 run, 1 h;
- warm: the gradient model as start, 1 h;
- lb1: local branching within Hamming radius 20 of the model, 10 min;
- lb2: warm start from lb1, 50 min.

Gurobi will compare a 10-minute warm run with the cold E2 run's incumbent at the same 10-minute mark (queued).

**Results (HiGHS, 65 circuits):**
- Final error, warm against cold: better on **32**, equal on 25, worse on 8. Proved optimal: cold 19, warm 20.
- Primal-dual integral lower with the warm start on 43 of 65, but the median ratio is 1.00.
- **HiGHS rarely improves on the model it was given.** It ends equal to the gradient model on 28 circuits and below it on 37, mostly by a few errors. Exceptions: mush rl falls from 80 to 8 and hecl cl-soft from 21 to 7.
- Local branching then warm (lb2) against warm alone: better 9, equal 49, worse 7.
- One crash: HiGHS's multi-threaded code aborted (`free(): invalid pointer`) on aust rl-soft, three times. A single-threaded run completed: 62 errors, not proved optimal.

**Findings.**
1. A warm start mostly helps by **giving HiGHS a good incumbent at time 0**: cold runs on krkp and spli, and on mush for cl, rl and pdt, never reach the gradient's quality in an hour.
2. A warm start does not make HiGHS prove optimality more often (19 against 20 proofs).
3. Local branching adds little.
4. A warm start can also hurt: on 8 small instances cold HiGHS ends better, because the start steers the search.

## E4 — planted m-of-n concepts: α-gates against DNFs

**Question.** When the target is an m-of-n concept, does one α-gate (k = 1) learn it, and does it generalise better than DNFs?

**Setup.**
- Targets: m-of-n concepts with n ∈ {6, 10, 14}, every m from 1 to n, label noise 0 / 5 / 10 %.
- α-gate: k = 1, 15 restarts over a portfolio of 5 initialisations.
- DNFs: k ∈ {1, 2, 5, 10, 20}.
- 2,700 runs in total.
- The portfolio was chosen in a pilot study (`summary/e4_pilot.csv`): prototype 0.3 recovered the target in 57 % of runs, uniform 0.5 with entropy in 55 %.

**Results.**

Mean test error, α-gate minus best DNF (negative = α-gate better), by m/n:

| noise | m/n ≤ 0.25 | 0.25–0.5 | 0.5–0.75 | 0.75–<1 | m = n (AND) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | +0.0003 | **−0.0950** | **−0.1025** | −0.0068 | +0.0044 |
| 0.05 | 0.0000 | **−0.0875** | **−0.0952** | −0.0065 | +0.0037 |
| 0.10 | +0.0011 | **−0.0762** | **−0.0934** | −0.0059 | +0.0031 |

Exact recovery of the planted (J, m), all noise levels:

| n | m = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 6 | 0.13 | 0.47 | 1.00 | 1.00 | 0.93 | 0.07 | | | | | | | | |
| 10 | 0.00 | 0.00 | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 0.67 | 0.00 | 0.00 | | | | |
| 14 | 0.00 | 0.00 | 0.00 | 0.73 | 1.00 | 1.00 | 1.00 | 0.73 | 1.00 | 1.00 | 0.13 | 0.00 | 0.00 | 0.00 |

**Findings.**
1. **The α-gate pays off for balanced thresholds.** For 0.25 < m/n < 0.75 it beats the best DNF (up to 20 terms) by 8–10 test-error points at every noise level. A DNF needs C(n, m) terms to express such a concept.
2. **In that range the planted concept is usually recovered:** in 73–100 % of runs, except 2-of-6 (47 %).
3. **At the extremes the α-gate neither helps nor hurts.** For m near 1 or near n the concept is an OR or an AND that a DNF expresses directly, and the test errors are within 0.7 points of each other. Recovery is low there because the target is almost constant (e.g. 1-of-14 is true on nearly every row), so many (J, m) fit the data equally well; test error stays at the noise level.
4. A run takes 80–220 s (15 restarts, one core).

## E5 — rule sets and rule lists against baselines

**Question.** How do gradient-trained circuits compare with established rule learners on held-out data?

**Setup.** 10-fold CV with the same folds for every method. Gradient rows use the best of 10 seeds per fold, by training error:
- exact and weighted-threshold itemset circuits from E10;
- α-gate circuits from 1,300 runs.

omegaps greedy and HiGHS CV rows (5 min per fold) come from `e56_exact`. For these, test accuracy is fold test errors / round(N/10).

**Results.** Mean test accuracy (%) over the 13 datasets, and average rank (full table in `summary/E5.md`):

| method | mean test acc | avg rank | rules / literals | median fit (s) |
| --- | ---: | ---: | --- | ---: |
| RIPPER | **90.51** | 9.15 | 5.2 / 16.3 | 0.3 |
| BRS (maxlen 3) | 89.98 | 9.04 | 4.3 / 12.0 | 35 |
| CART depth 5 | 89.71 | **7.69** | 17.2 leaves / 77.5 | 0.0 |
| grad exact cl-soft (α-gates) | 89.34 | 9.19 | k = 5 | 22.5 |
| grad exact rl | 89.06 | 8.77 | k = 5 | 2.6 |
| grad weighted-threshold rl | 88.98 | 8.15 | k = 5 | 2.5 |
| grad exact rl-soft | 88.50 | 11.46 | k = 5 | 21.8 |
| grad exact cl | 88.46 | 9.88 | k = 5 | 2.2 |
| RL-Net (10 rules) | 88.37 | 11.65 | 10 / 156 | 223 |
| grad weighted-threshold cl | 87.80 | 11.12 | k = 5 | 2.1 |
| CART depth 3 | 87.39 | 13.23 | 6.7 / 19.1 | 0.0 |
| CORELS | 86.89 | 13.04 | 2.3 / 4.5 | 5.9 |
| DR-Net | 86.64 | 12.23 | 39 / 584 | 45 |
| omegaps greedy rl | 86.57 | 12.31 | k = 5 | 0.0 |
| RL-Net (5 rules) | 86.47 | 14.27 | 5 / 60 | 223 |
| imodels GreedyRuleList | 84.10 | 14.77 | 4.5 / 4.5 | 0.0 |
| omegaps HiGHS (5 min/fold), cl / rl / pdt | 79.0 / 77.7 / 76.8 | 16.1–16.5 | k = 5 | 300 |
| omegaps greedy cl-soft / rl-soft | 63.3 | 22.3 | — | 0.0 |

**Findings.**
1. **Gradient circuits are competitive with the best rule learners.** The best variants (α-gate concept learning 89.3 %, rule lists 89.1 %) are about 1 point behind RIPPER and level with BRS and CART-5. They beat CORELS, DR-Net, RL-Net and the greedy learners, at a fixed size of 5 rules.
2. **α-gates help concept learning:** 89.34 against 88.46 for plain itemset terms. They do not help rule lists (88.50 vs 89.06).
3. Exact relaxation against weighted threshold: better for cl (88.46 vs 87.80), level for rl (89.06 vs 88.98). See also E10.
4. **An exact solver under a time limit generalises badly.** omegaps HiGHS, stopped after 5 minutes per fold, scores 77–79 % because its incumbents are poor. omegaps greedy for α-gates returns trivial models (63 %) and needs a fix.
5. **The default BRS never finishes.** With imodels' default `maxlen=10` it enumerates all 10-literal combinations before fitting and never ended (130 of 130 folds timed out at 30 min). It was rerun with `maxlen=3`, the rule length of the BRS paper.

## E6 — itemset trees against DL8.5 and CART

**Question.** Do depth-2 trees whose node tests are itemsets (pdt) gain over optimal single-item trees (DL8.5) and CART?

**Setup.**
- Itemset trees: gradient pdt at depths 2 and 3; omegaps greedy and HiGHS depth 2 (5 min per fold).
- DL8.5: optimal trees at depths 2, 3 and 4, plus depth 2 over single items and item pairs ("pairs").
- CART: depths 2, 3 and 4.
- 10-fold CV.

**Results** (means over 13 datasets):

| method | train acc | test acc | internal nodes | items in tests | fit (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CART depth 2 | 86.52 | 84.59 | 2.7 | 2.7 | 2.0 |
| DL8.5 depth 2 (optimal) | 88.21 | 84.70 | 2.8 | 2.8 | 2.3 |
| **pdt depth 2, gradient** | 90.26 | 85.88 | 3.0 | 11.9 | 15.5 |
| pdt depth 2, omegaps greedy | 88.43 | 86.25 | — | — | 0.0 |
| pdt depth 2, omegaps HiGHS 5 min | 80.35 | 76.76 | — | — | 291 |
| DL8.5 depth 2, items + pairs | **91.51** | 87.57 | 3.0 | 5.2 | 2.8 |
| CART depth 3 | 90.49 | 87.39 | 5.7 | 5.7 | 2.0 |
| pdt depth 3, gradient | 92.45 | 87.82 | 7.0 | 22.1 | 33.8 |
| DL8.5 depth 3 | 92.54 | 88.14 | 6.4 | 6.4 | 3.0 |
| CART depth 4 | 93.41 | 89.54 | 10.5 | 10.5 | 1.9 |
| DL8.5 depth 4 | 95.55 | 89.12 | 13.2 | 13.2 | 51.5 |

**Findings.**
1. **Itemset tests pay off at fixed depth.** A depth-2 itemset tree has higher training accuracy than the optimal depth-2 single-item tree on 10 of 13 datasets, and higher test accuracy (85.9 against 84.7).
2. **Optimal pair tests beat gradient itemset tests at depth 2.** DL8.5 with pairs has the higher training accuracy on 9 of 13 datasets (the gradient on 3, one tie) (91.5 vs 90.3) and on test accuracy (87.6 vs 85.9). So the gradient pdt is far from the depth-2 itemset optimum, which must be at least as good as the optimal pair tree.
3. At depth 3 the advantage is gone: pdt3 87.8 against DL8.5-d3 88.1 and CART-d3 87.4.
4. Itemset trees put more items in each test (11.9 for depth 2) than pair trees (5.2): fewer nodes, but not smaller.

## E7 — exactly-one clustering with a minimum cluster size

**Question.** Can the exact relaxation learn k clusters, each described by an itemset, such that every row is covered by exactly one cluster? Is the CP 2019 objective meaningful?

**Setup.**
- Settings: 13 datasets × k ∈ {2, 3, 5} × minimum cluster size {5 %, 10 %} = 78, with the CP 2019 objective (errors = rows not covered exactly once).
- 39 more settings with a descriptive objective: errors first, then the longest descriptions (λ = −1/(k·m+1)), minimum size 10 %.
- Gradient: unconstrained, and with a Lagrangian minimum-size penalty (dual ascent on μ); 5 seeds.
- Gurobi: 15 min, 16 threads.

**Results.**
- **The unconstrained CP 2019 objective is degenerate.** 364 of 390 gradient runs reach 0 errors, and 337 of those violate the minimum size (tiny or empty clusters).
- **With the minimum size (CP 2019 objective, 78 settings):**
  - The gradient (Lagrangian, best of 5) is feasible on 68 and feasible with 0 errors on 34.
  - Gurobi proves optimality on 65 and finds 0 errors on 44 of the 61 settings where it reports an error count. The first 17 Gurobi runs predate that field.
  - On the 54 settings where the gradient is feasible and Gurobi reports errors, the gradient is better on **10**, equal on 24 and worse on **20**.
  - All 10 wins are on krkp, mush and spli, where Gurobi times out with hundreds of errors (e.g. mush k = 5, 10 %: 272 against 3,152).
- **Descriptive objective (39 settings):** the gradient is feasible on 31 and Gurobi proves optimality on 19. On the 31 feasible settings the gradient is better on 5, equal on 16 and worse on 10. The 5 wins are krkp k = 3, 5 and mush k = 2, 3, 5, for example:
  - krkp k = 3, gradient 0 against Gurobi 320;
  - mush k = 2, gradient 0 against Gurobi 840.

  On 5 of the 13 k = 5 settings the gradient ends infeasible, with a giant cluster of 150–500 items.
- Clusters do not follow the class labels: purity 0.70–0.73, NMI 0.10–0.16.

**Findings.**
1. **The minimum size is needed.** Without it the CP 2019 objective is solved by trivial partitions; with it the problem becomes meaningful.
2. **One-hot attributes still make exact partitions easy.** Any attribute's value split covers each row exactly once, so many settings still have 0-error optima. The descriptive objective separates these solutions.
3. **Gurobi for small data, the gradient for large.** Gurobi is the right tool on small datasets, where it is better on about a third of the settings and never worse. On the largest datasets the gradient method finds partitions, often exact ones, that Gurobi cannot reach in 15 minutes.
4. **Its weak point is k = 5 with the descriptive objective,** where the Lagrangian does not reach feasibility.

## E8 — Boolean matrix factorisation

**Question.** How does the exact relaxation with block rounding and polish compare with BMF heuristics and solvers?

**Setup.**
- Settings: 13 datasets (data matrix with the labels) × k ∈ {2, 5, 10} = 39.
- Gradient: exact relaxation, block-coordinate T1 rounding and block polish; best of 5 seeds.
- ASSO: best τ, with and without the same polish.
- omegaps greedy: 1 h, plus a 4,000 s guard.
- HiGHS: 1 h, only for n·d·k ≤ 3·10⁶.
- Gurobi: 15 min, warm-started from the better of the gradient and ASSO + polish models (queued).

**Results** (reconstruction error in cells; full table `summary/E8.md`):
- Gradient best against ASSO: better on **32 of 39**, worse on 7.
- Against ASSO + polish: better on 12, equal on 3, **worse on 24**.
- Against omegaps greedy: better on **34 of 35**, equal on 1. Greedy did not finish within 4,000 s on mush and spli with k = 5 and 10, overrunning its own 1 h limit.
- Against HiGHS: better on 13 of 15, worse on 2 (audi k = 2: 2,102 against 1,988; zoo k = 5: 346 against 344).
- Mean % of cells wrong:

  | method | mean % cells wrong |
  | --- | ---: |
  | gradient | 15.5 |
  | ASSO | 16.2 |
  | ASSO + polish | **14.7** |
  | greedy (35 settings) | 21.5 |
  | HiGHS (15 settings) | 19.2 |

**Findings.**
1. **The gradient method beats every method it does not share a step with:** ASSO, greedy and the time-limited MIP.
2. **The polish matters more than the starting point.** Applying the same block polish to ASSO gives the best results on 24 of 39 settings.
3. A good BMF pipeline is therefore: run ASSO and the gradient method, polish both, keep the better (this is the Gurobi warm start).

## E9 — scaling

**Question.** How do training time and quality grow with the number of rows N, items m and terms k?

**Setup.**
- Data: synthetic, a planted 5-term DNF over 3-item terms plus 5 % label noise.
- Axes: N from 10³ to 10⁶ (m = 50, k = 5); m from 25 to 800 (N = 10⁴, k = 5); k from 2 to 40 (N = 10⁴, m = 100).
- Tasks: cl and rl, 3 seeds each.
- Methods: gradient (1,000 epochs, one thread), omegaps greedy, HiGHS (600 s, only for N ≤ 10⁵).

**Results** (means over seeds; full tables in `summary/E9.md`):

| N | grad error (cl) | grad time (s) | greedy error | HiGHS error | HiGHS time (s) | planted model error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 113 | 31 | 289 | 144 | 619 | 54 |
| 10,000 | 1,356 | 37 | 3,514 | 4,691 | 760 | 496 |
| 30,000 | 1,516 | 52 | 10,935 | 14,428 | 4,619 | 1,516 |
| 100,000 | 11,794 | 223 | 35,998 | no result in 8 h | > 28,800 | 5,012 |
| 1,000,000 | 113,043 | 971 | 369,303 | not run | — | 49,945 |

- Gradient time per epoch grows as **N^0.54**.
  - m axis: from 43 s (m = 25) to 742 s (m = 800).
  - k axis: from 28 s (k = 2) to 113 s (k = 40).
- Along k, the gradient error falls to the planted error once k ≥ 10 (513 against 514).
- HiGHS ignores its 600 s limit on large models:
  - N = 30k: 1.3–2 h;
  - m = 800: about 3 h;
  - k = 40: 0.8–2.3 h, and the rl runs first ran out of 24 GB.

  They were redone with 8 h and 64 GB. At N = 100k all 6 runs still produced no result within 8 h.

**Findings.**
1. **The gradient method scales.** 10⁶ rows train in 16–19 minutes on one core, and time grows sublinearly in N per epoch.
2. **It does not always find the planted model.** With k = 5 its error is 1–2.7× the planted model's error: it hits the planted model exactly at N = 30k (cl), but stays at 2.3× at 10⁶ rows. With k ≥ 10 terms it reaches the planted error.
3. **Greedy is fast but poor.** It is about 3× worse than the gradient on error.
4. **HiGHS stops being useful beyond about 10⁴ rows,** where its incumbent becomes worse than greedy's. At 10⁵ rows it gives no model at all within 8 h.

## E10 — stability over seeds and CV folds

**Question.** Does the exact relaxation give better and more stable held-out accuracy than the weighted threshold?

**Setup.** 13 datasets × {cl, rl} × {exact, weighted threshold} × 10 folds × 10 seeds = 5,200 runs.

**Results** (averages over datasets; per-dataset table in `summary/E10.md`):

| task | method | test acc | train acc | seed sd | fold sd |
| --- | --- | ---: | ---: | ---: | ---: |
| cl | exact | **87.42** | 91.95 | **2.82** | 3.96 |
| cl | weighted threshold | 86.72 | 91.79 | 3.12 | 4.03 |
| rl | exact | **86.55** | 90.51 | **3.74** | 3.64 |
| rl | weighted threshold | 86.45 | 90.30 | 4.04 | 3.72 |

**Findings.**
1. **On held-out data the exact relaxation is slightly better** (+0.7 points cl, +0.1 rl) and less sensitive to the seed: seed sd is 0.3 lower for both tasks.
2. The differences are small next to fold variability (about 4 points).

---

## Conclusions

1. **The theory holds numerically** (E0, E1). The exact relaxation is exact, and T1 rounding never raises the relaxed loss. The "no rounding gap" property belongs to T1 rounding: plain 0.5 thresholding of the exact relaxation can still lose badly.
2. **The 1-flip polish matters most for final quality** (E1, E8). After polishing, the exact and weighted-threshold relaxations are close on training error; the exact one is slightly better and more stable on test data (E10). The two-phase hybrid is the best variant overall.
3. **The method is strongest where MIP solvers fail: large data** (E2, E3, E7, E9). On mush, krkp and spli, and on synthetic data up to 10⁶ rows, it finds models that HiGHS and Gurobi cannot reach. On small data, Gurobi finds better optima within minutes.
4. **m-of-n gates are worth having** (E4, E5). They win clearly on balanced threshold concepts and raise concept-learning accuracy on real data, to 89.3 %. That is about level with BRS and CART-5 and 1 point behind RIPPER.
5. **Itemset trees beat single-item trees at the same depth, but the gradient is not optimal for them** (E6). DL8.5 over pairs beats the gradient on depth-2 trees.

## Changes made to run the plan

All changes are on branch `experiments` of `omegaps`.

- **New drivers:** `relax/e0_crosscheck.py`, `e4_init_study.py`, `e5_baselines.py`, `e6_trees.py`, `e7_cluster.py`, `e8_bmf.py` and `e9_scaling.py`.
- **New library code:**
  - `relax/omegaps_relax/mip_grb.py`: Gurobi formulations for cl, rl, pdt, cc (with minimum size) and BMF, including α-gates.
  - `relax/omegaps_relax/extras.py`: Lagrangian minimum-size clustering; ASSO; block rounding and polish for BMF.
  - `relax/grb_queue.py`: file-based queue for the 2-session Gurobi license.
- **Relaxation library:**
  - Poisson-binomial by DFT for large α-gates.
  - α initialisation options.
  - Joint item / α moves in the soft polish.
  - α range capped at the largest row count in T1.
- **E4:** a 5-initialisation portfolio with restarts, because the original α learner did not recover planted concepts.
- **E7:** a minimum cluster size (Lagrangian) and a descriptive objective, because the CP 2019 objective has trivial optima.
- **HPC:**
  - `hpc/env.sh` for the CECI modules.
  - sbatch scripts for every experiment.
  - `hpc/make_grb_tasks.py` and `hpc/grb_worker.sbatch`.
  - Reruns: `hpc/e9_mip_rerun.sbatch` (`relax/e9_scaling.py --mip-only`).
- **Analysis:** `relax/analysis/summarize.py` (see below).

## Reproduce

Runs live in `omegaps-runs/` under the user's `$GLOBALSCRATCH` on both clusters: a checkout of this branch with a `.venv`, `data/` and `results/`. To rebuild the tables:

```bash
source hpc/env.sh                                   # modules + venv
python relax/analysis/summarize.py --results results                     # all, into results/summary/
python relax/analysis/summarize.py --results results --exp E2,E3         # some experiments
python relax/analysis/summarize.py --results results --out reports/summary   # refresh this snapshot
```

Each run writes:
- `progress.md`: runs found against runs planned;
- `E0.md` … `E10.md`: one file per experiment;
- `summary.md`: everything in one file;
- the CSV tables behind each section.
