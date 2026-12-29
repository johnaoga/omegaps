# Gradient learning of pattern-set circuits without a rounding gap — experiment report

Every experiment of the plan (E0–E10) was run again on the CECI clusters (lemaitre4 and manneback), whatever its earlier status. A second round of follow-up experiments (E4T, E5b–E14, bounds) answers the questions the first round left open; see [Follow-up experiments](#follow-up-experiments). A third round (X1–X9, the memorandum of changes) is under [Memorandum experiments](#memorandum-experiments-x1x9). This report gives each experiment's question, setup, results and findings. The numbers come from the tables in [`summary/`](summary/). Those tables are a snapshot made by `relax/analysis/summarize.py` and `relax/analysis/stats.py` on 22–23 Dec 2026 (see [Reproduce](#reproduce)).

## Status

| # | Question | Runs | Status | Main finding |
| --- | --- | --- | --- | --- |
| E0 | Are the closed forms exact, and does the evaluator match omegaps? | 360 models + brute force | Done | Largest error 5.8e-15; 360 of 360 models match `omegaps eval`; T1 rounding never ends above F(θ) in 1,950 runs |
| E1 | How large is each relaxation's rounding gap? | 1,950 + 390 hybrid | Done | T1 rounding never ends above F(θ). Rounding the exact relaxation at 0.5 still loses on 12 of 390 runs, by up to 36 points. After polishing, exact and weighted-threshold are equally often best (23 of 39) |
| E2 | How far is gradient + polish from the MIP? | 2,600 gradient runs, 65 HiGHS, 65 Gurobi | Done | Beats or ties HiGHS (1 h) on 38 of 65 circuits and Gurobi (20 min) on 28 of 65: wins on all large-data circuits, loses on small data. With ILS (E13) it beats or ties Gurobi on 64 of 65 |
| E3 | Does a gradient warm start help the MIP? | 65 × (cold, warm, lb1, lb2) HiGHS, 65 Gurobi | Done | HiGHS warm better than cold on 32 of 65, worse on 8. Gurobi warm better than cold at the same 10 min on 33 of 65, worse on 12 |
| E4 | When do m-of-n gates pay off? | 2,700 | Done | For 0.25 < m/n < 0.75 the α-gate is 8–10 test-error points better than the best DNF. At the extremes they tie |
| E5 | Rule sets and lists against baselines | 1,170 baseline folds + 1,300 α-gate + 5,200 (E10) runs + 130 omegaps CV runs | Done | Gradient circuits 88.5–89.3 % mean test accuracy; RIPPER 90.5, BRS 90.0, CART-5 89.7, RL-Net 88.4, CORELS 86.9, DR-Net 86.6. No difference is significant after correction (see STATS) |
| E6 | Itemset trees against DL8.5 and CART | 1,170 folds + omegaps CV | Done | Depth-2 itemset trees beat optimal depth-2 DL8.5 trees (train 90.3 vs 88.2, test 85.9 vs 84.7). DL8.5 on item pairs is better still (91.5 / 87.6) |
| E7 | Exactly-one clustering with a minimum size | 117 settings × 5 seeds + 117 Gurobi | Done | The CP 2019 objective is degenerate; a minimum size fixes it. Gurobi proves optima on small data and is better there; the gradient wins only where Gurobi times out (krkp, mush, spli) |
| E8 | Boolean matrix factorisation | 39 settings | Done (Gurobi on 35; the 4 largest skipped) | Gradient beats ASSO on 32 of 39 and omegaps greedy on 34 of 35, but ASSO + polish beats it on 24 of 39. Gurobi improves the better start on 22 of 35 |
| E9 | Scaling | 108 settings | Done (HiGHS: no result at N = 100k in 8 h) | Gradient time per epoch grows as N^0.54. 10⁶ rows train in 16–19 min. HiGHS cannot cope at N ≥ 30k |
| E10 | Stability over seeds and folds | 5,200 | Done | Exact beats weighted threshold on test accuracy (cl 87.4 vs 86.7; rl 86.6 vs 86.5), with lower seed variance; neither difference is significant |
| E4T | Why do α-gates beat DNFs in E4? | theory + 30 (n, m) searches | Done | A k-term DNF must disagree with a balanced m-of-n concept on at least (C(n,m) − k)/((n−m+1)2ⁿ) of inputs; the best 20-term DNF found is 7–17 % off at balanced m, close to E4's learned DNFs |
| E5b/c | Checklists, Logic of Hypotheses, DiBRL, RuleNaps | 13 × 10 folds each | Done | One α-gate (k = 1) 88.0 % vs the checklist MIP 87.0 %. LoH 84.8–85.8 %. DiBRL (32+32 units) has the best mean accuracy, 91.1 %, with 2,199 literals. RuleNaps produces no class rule with any setting and is left out (see E5c-R) |
| E6b | DL8.5 over mined and gradient-learned itemsets | 13 × 10 folds × 5 methods | Done | DL8.5 depth 3 over gradient itemsets: 89.2 % test, above DL8.5 depth 3 (88.1) and level with DL8.5 depth 4 (89.1) |
| E6c | Controls for the hybrid trees: do they need the gradient itemsets? | 13 × 10 folds × 6 configs | Done | No: the same number of top-gain mined itemsets (support 3 %) gives 89.9 % against 89.2 % (p = 0.62). Gradient itemsets beat items alone and random itemsets of the same sizes (fold-level p = 0.011 and 0.001) |
| E6d | Positioning experiments for the hybrid trees (FRINGE, MMRFS, guarantee, m-of-n tests, support, bounds) | 13 × 10 folds × 18 configs | Done | Items + gradient itemsets + learned m-of-n gates: 90.5 % at depth 3, the best tree (+1.4 over itemsets alone; +0.7 over top-gain mining, fold-level p = 0.048, dataset-level p = 0.57: not significant). *Audit A4:* the m-of-n configuration also adds extra hard circuit patterns (its pool is larger on 58 of 130 folds), so the gain is not isolated to non-AND gates. Itemsets alone beat FRINGE but only match MMRFS (90.1 %). The guarantee holds wherever DL8.5 finishes, and is loose |
| E7b | Augmented Lagrangian and repair for min-size clustering | 117 settings × 5 seeds × 2 | Done | The repair step makes every setting feasible; the augmented Lagrangian itself adds nothing over the Lagrangian |
| E9b | Train K > 5 patterns, prune to 5 | 7 N × 2 tasks × 3 K × 3 seeds | Done | K = 10 or 20 then pruning recovers all 5 planted terms in all 3 seeds on 27 of 28 settings (K = 5 directly: 3 of 14) |
| E10h | Hybrid relaxation on held-out data | 2,600 | Done | Hybrid = exact on test accuracy; better than weighted threshold for cl (+0.57, p = 0.004) |
| E11 | Is the relaxation needed? | 65 circuits × 5 starts × 10–100 seeds | Done | Per start, the gradient is best (large data: 4.1 % vs 5.8 % from random). 100 random restarts with swap moves, cheaper than 10 gradient runs, are as good |
| E12 | Size against accuracy | 3 tasks × 5 k × 13 × 10 folds × 5 seeds | Done | Accuracy rises with k up to 5 (cl 81.8 → 88.3 %), then by about 1 point to k = 10. Only cl with k = 1 is on the accuracy/literals Pareto front |
| E13 | Stronger local search (swaps, permutations, ILS) | 65 × 2 starts × 10 seeds | Done | The best of the 20 ILS runs (10 seeds × 2 starts, 150 s each) beats or ties Gurobi (20 min) on 64 of 65 circuits, strictly better on 31; reaches 20 of Gurobi's 21 proved optima. *Audit:* one median random run beats or ties it on 57, one median gradient run on 51; the 150 s is a soft cap (the gradient fit and final polish are not stopped at it) |
| E14 | Why do α-gates help cl but not rl? | 13 × 2 tasks × 3 variants × 5 seeds × 10 folds | Done | Started from the itemset model, α-gates improve both train and test, for cl and rl; from scratch they use 3–4× more literals |
| Bounds | Why the MIP bound is 0; certificates and an imposed lower bound | 65 + 50 + 31 Gurobi | Done | The LP relaxation reaches 0 errors with every selection at ½; the only non-zero bounds are mostly the trivial duplicate-row bound. An imposed decomposition bound proves no new optimum; cutoff tests decide 1 of 31 (a 0-error model for hecl rl-soft) |

All runs are finished, including the Gurobi queue (two workers; the WLS academic license allows two sessions; 432 tasks, none failed). The progress table (`summary/progress.md`) lists runs found against runs planned for every component.

## Setup common to all experiments

- **Data**: the 13 CP4IM datasets: audi, aust, hecl, hepa, krkp, lymp, mush, prtu, soyb, spli, ttt, vote, zoo. "Large" below means krkp, mush and spli (3,190–8,124 rows); the other 10 have at most 958 rows.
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
- **Budgets** (decided 29 Dec 2026). The MIP comparisons (E2, X3) give Gurobi 20 min on 16 threads and our search one core for 150 s. This favours the solver, so "the search still wins" is the conservative reading, and we keep it. Two equal-budget controls (F11) show what the budget buys:
  - Gurobi from the same greedy start at 150 s on one thread reaches our search's result on 20 of 65 circuits, against 35 with 20 min × 16 threads, and never beats it.
  - Local-MIP (CP 2024) at 150 s on one core reaches it on 16, and also never beats it.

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
- Gurobi: cold start, 20 min, 16 threads (65 of 65).

**Results** (training errors; full table in `summary/E2.md` and `summary/e2_gradient_vs_mip.csv`):
- **Against HiGHS 1 h:** the gradient's best model is at least as good on **38 of 65** circuits and strictly better on **26**. By circuit (≤ / <): cl 9/6, rl 10/8, pdt 7/5, cl-soft 5/2, rl-soft 7/5.
- HiGHS proves optimality on 19 circuits. The gradient finds that optimum on 9 of them.
- **Against Gurobi 20 min (65 circuits):** the gradient is at least as good on 28 and strictly better on 17.
  - On the 15 large-data circuits (krkp, mush, spli) it is strictly better on 13 and ties on the other 2 (mush α-gates, both 0).
  - On the 50 small-data circuits it is at least as good on only 13 and strictly better on 4.
  - Gurobi proves 21 optima, all of them 0-error ones except prtu pdt (43) and soyb cl-soft (5).
  - Gurobi beats HiGHS on 32 of the 65 circuits, ties on 24 and loses on 9.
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
2. **On small data Gurobi wins against this pipeline.** For aust, hecl, hepa and lymp, a 20-minute Gurobi solve finds clearly better models, especially for α-gates (hecl rl-soft: 2 vs 17). The gap comes from the 1-flip polish, not from the relaxation: with swap and permutation moves and 150 s of iterated local search (E13) the gradient model reaches Gurobi's error or better on 49 of the 50 small-data circuits.
3. **MIP lower bounds are almost useless here.** Gurobi's final bound is below 1 error on 47 of the 65 circuits, so it proves optimality only when it reaches 0 errors. The non-zero bounds are on prtu (15–43), soyb (2–5), spli (1) and a few pdt circuits; on prtu, soyb and spli they mostly equal the trivial bound from identical rows with different labels (15, 2 and 1 errors). [Bounds](#bounds--why-the-mip-bound-is-0-certificates-and-an-imposed-lower-bound) explains why.
4. Prototype initialisation is the better default.

## E3 — does a gradient warm start help the MIP?

**Question.** Does starting a MIP solver from the gradient model help, and does local branching around it?

**Setup.** For each of the 65 circuits, the best of 5 gradient seeds is given to HiGHS in four configurations:
- cold: the E2 run, 1 h;
- warm: the gradient model as start, 1 h;
- lb1: local branching within Hamming radius 20 of the model, 10 min;
- lb2: warm start from lb1, 50 min.

Gurobi compares a 10-minute warm run with the cold E2 run's incumbent at the same 10-minute mark (65 circuits).

**Results (HiGHS, 65 circuits):**
- Final error, warm against cold: better on **32**, equal on 25, worse on 8. Proved optimal: cold 19, warm 20.
- Primal-dual integral lower with the warm start on 43 of 65, but the median ratio is 1.00.
- **HiGHS rarely improves on the model it was given.** It ends equal to the gradient model on 28 circuits and below it on 37, mostly by a few errors. Exceptions: mush rl falls from 80 to 8 and hecl cl-soft from 21 to 7.
- Local branching then warm (lb2) against warm alone: better 9, equal 49, worse 7.
- One crash: HiGHS's multi-threaded code aborted (`free(): invalid pointer`) on aust rl-soft, three times. A single-threaded run completed: 62 errors, not proved optimal.

**Results (Gurobi, 65 circuits):**
- At the same 10-minute mark, warm is better than cold on **33**, equal on 20 and worse on 12. Every cold run had an incumbent by then.
- Warm after 10 minutes against cold after 20: better 20, equal 28, worse 17.
- The primal integral over the first 10 minutes is lower with the warm start on 37 of 56.

**Findings.**
1. A warm start mostly helps by **giving HiGHS a good incumbent at time 0**: cold runs on krkp and spli, and on mush for cl, rl and pdt, never reach the gradient's quality in an hour.
2. A warm start does not make HiGHS prove optimality more often (19 against 20 proofs).
3. Local branching adds little.
4. A warm start can also hurt: on 8 small instances cold HiGHS ends better, because the start steers the search.
5. **Gurobi uses a warm start better than HiGHS.** Half its warm runs are ahead of the cold run at the same time, and a 10-minute warm run beats or ties a 20-minute cold run on 48 of 65.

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
5. E4T explains the gap theoretically: it is a representation gap for n = 10 and 14, a learning gap for n = 6.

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
2. **α-gates help concept learning:** 89.34 against 88.46 for plain itemset terms. Trained from scratch they do not help rule lists (88.50 vs 89.06); started from the itemset model they do (E14).
3. Exact relaxation against weighted threshold: better for cl (88.46 vs 87.80), level for rl (89.06 vs 88.98). See also E10.
4. **An exact solver under a time limit generalises badly.** omegaps HiGHS, stopped after 5 minutes per fold, scores 77–79 % because its incumbents are poor.
5. **omegaps greedy for α-gates had a bug, now fixed.** Every soft gate started at α = 0, which is true on every row, so no single flip could lower the error and the greedy returned the majority-class model (63.3 %). It now starts with α = 1 (`GreedyConfig::soft_alpha_one`, with a regression test). After the fix: cl-soft 83.8 %, rl-soft 85.3 %. The pre-fix rows are kept as `omegaps-greedy-alpha0-*`.
6. **The default BRS never finishes.** With imodels' default `maxlen=10` it enumerates all 10-literal combinations before fitting and never ended (130 of 130 folds timed out at 30 min). It was rerun with `maxlen=3`, the rule length of the BRS paper.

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
5. Combining both, DL8.5 over gradient-learned itemsets, gives the best trees (E6b).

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
4. **Its weak point is k = 5 with the descriptive objective,** where the Lagrangian does not reach feasibility. A repair step fixes this (E7b).

## E8 — Boolean matrix factorisation

**Question.** How does the exact relaxation with block rounding and polish compare with BMF heuristics and solvers?

**Setup.**
- Settings: 13 datasets × k ∈ {2, 5, 10} = 39. *Audit:* the factorised matrix is the item matrix without the class label (e.g. audi 216 × 148), not "with the labels". Every method uses the same matrix.
- Gradient: exact relaxation, block-coordinate T1 rounding and block polish; best of 5 seeds.
- ASSO: best τ, with and without the same polish.
- omegaps greedy: 1 h, plus a 4,000 s guard.
- HiGHS: 1 h, only for n·d·k ≤ 3·10⁶.
- Gurobi: 15 min, warm-started from the better of the gradient and ASSO + polish models (35 of 39; the 4 largest matrices are skipped).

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

- Gurobi (35 settings) improves on its start on **22**, ties on 13: 14.62 % of cells wrong against 14.76 % for the start. Its bound is non-zero only for k = 2 (13 of 13 settings) and twice for k = 5.

**Findings.**
1. **The gradient method beats every method it does not share a step with:** ASSO, greedy and the time-limited MIP.
2. **The polish matters more than the starting point.** Applying the same block polish to ASSO gives the best results on 24 of 39 settings.
3. A good BMF pipeline is therefore: run ASSO and the gradient method, polish both, keep the better, and give it to Gurobi, which still improves it on 22 of 35 settings.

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
2. **It does not always find the planted model.** With k = 5 its error is 1–2.7× the planted model's error: it hits the planted model exactly at N = 30k (cl), but stays at 2.3× at 10⁶ rows. With k ≥ 10 terms it reaches the planted error, and training 10 patterns then pruning to 5 recovers the planted model (E9b).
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

## Follow-up experiments

These experiments answer the questions the first round left open. Their tables are in `summary/E4T.md`, `E5B.md`, `E6B.md`, `E7B.md`, `E9B.md`, `E11.md`, `E13.md`, `E14.md`, `BOUNDS.md` and `STATS.md`.

### E4T — why α-gates beat DNFs on balanced m-of-n concepts

**Question.** Can the 8–10-point gap of E4 be justified theoretically, or is it a learning failure?

**Setting.** As in E4: x uniform on {0,1}^d, target f(x) = [at least m of the n relevant bits are 1], label noise η. For any classifier g, test error = η + (1 − 2η)·δ(g, f), with δ the probability that g and f disagree. One α-gate represents f exactly (δ = 0).

**Proposition 1 (size).** Every DNF equal to f has at least C(n, m) terms.
*Proof.* A point with exactly m ones among the relevant bits is true. A term covering it can contain only positive literals on those m ones. If it had fewer than m of them, turning off one of the point's ones that the term does not mention would give a false point the term still covers. So each such point needs its own term, with exactly its m ones.

**Proposition 2 (approximation).** Every DNF g with k terms has
δ(g, f) ≥ max(0, C(n, m) − k) / ((n − m + 1)·2ⁿ).
*Proof sketch.* Count, between the slice of points with m ones and the slice with m − 1 ones, the points g gets right on the first and wrong on the second. A covered point of the m-slice whose term has fewer than m positive literals has a covered, false neighbour in the (m − 1)-slice. At most k points of the m-slice are covered only by terms with exactly m literals. Each point of the (m − 1)-slice has n − m + 1 neighbours in the m-slice. Missing a point of the m-slice costs 2⁻ⁿ; covering a neighbour below costs at least 2⁻ⁿ/(n − m + 1). (The full proof is in `relax/analysis/e4_theory.py`.)

**Consequences.**
- The bound is 0 when C(n, m) ≤ k: with k = 20, for every m when n = 6, and for m ∈ {1, n − 1, n} when n = 10 or 14. It is tiny when m is near 1 or n, because those slices hold little mass. This is why E4's extremes tie.
- It peaks at m ≈ n/2: 3.8 % for n = 10, m = 5 and 2.6 % for n = 14, m = 7.

**Upper bracket.** The bound is not tight, so we also searched for the best 20-term DNF on the full cube (every point once, which is the exact uniform distribution; exact relaxation, T1, swap moves and 30 s of ILS, best of 3 seeds).

| n | m | C(n, m) | lower bound (k = 20) | best 20-term DNF found | E4 learned DNF | E4 α-gate |
| --: | --: | --: | --: | --: | --: | --: |
| 6 | 2 | 15 | 0 | 0 | 0.096 | 0.032 |
| 6 | 3 | 20 | 0 | 0 | 0.029 | 0 |
| 10 | 4 | 210 | 0.027 | 0.074 | 0.109 | 0 |
| 10 | 5 | 252 | 0.038 | 0.113 | 0.144 | 0 |
| 10 | 6 | 210 | 0.037 | 0.107 | 0.136 | 0 |
| 14 | 6 | 3003 | 0.020 | 0.118 | 0.146 | 0 |
| 14 | 7 | 3432 | 0.026 | 0.167 | 0.188 | 0 |
| 14 | 8 | 3003 | 0.026 | 0.160 | 0.188 | 0.023 |

δ values; E4 columns convert E4's noise-free test error, best over k. All 30 (n, m) pairs are in `summary/E4_theory.md`.

**Findings.**
1. **The gap is mostly representational.** For n = 10 and 14 at balanced m, even the best 20-term DNF found on the exact distribution disagrees with the target on 7–17 % of inputs, and E4's learned DNFs are only 2–4 points worse than that. *Audit A10:* this does not follow. The proved lower bound at n = 14, m = 7, K = 20 is about 2.6 %, against 16.4 % for the best DNF found, and the true optimum lies somewhere in between. What is proved: exact representation needs C(n, m) terms, and every K-term DNF has an approximation gap of at least the bound. Also, E4 / X5 chose the DNF's k on held-out data, an oracle comparator that favours the DNF.
2. **For n = 6 the gap is a learning gap.** An exact 20-term DNF exists (C(6, 3) = 20), yet E4's DNFs stay up to 9.6 points off. With 6 relevant bits and finite samples, the DNF learner does not find it.
3. **The extremes tie for a reason.** When C(n, m) ≤ k, or the m-slice has little mass, a k-term DNF is (almost) exact, so the α-gate has nothing to gain.

### Bounds — why the MIP bound is 0, certificates and an imposed lower bound

**Why the bound stays at 0.** In every formulation the LP relaxation reaches 0 errors with fractional selections. For concept learning with k ≥ 2: set every item-selection, pattern-selection and cover variable to ½. The linking constraints hold, every negative row stays at output 0, and every positive row reaches output 1 through two half-covered patterns. This construction is for concept learning. For rule lists and trees the final Gurobi bound is also below 1 on most circuits, and a final bound below 1 means the root LP bound is below 1: their LP relaxations also reach (almost) 0 errors. Cuts do not remove these fractional solutions, so the bound rises only by branching. With thousands of binary variables, branching does not get far within 20 minutes:
- Gurobi's final bound is below 1 error on 47 of the 65 E2 circuits, and below 1 on 83 of the 117 E2 + E3 runs.
- The non-zero bounds are on prtu (15–43), soyb (2–5) and spli (1), plus a few pdt circuits (hepa 1.1, lymp 1.3, vote 3.9). On prtu, soyb and spli most of them equal the trivial bound from identical rows with different labels: 15, 2 and 1 errors. Only prtu pdt (43) and soyb cl-soft (5) are proved optimal with a non-zero error.

**Experiments** (full tables in `summary/BOUNDS.md`):
1. **Local certificates.** Gurobi restricted to Hamming radius 5 and 20 around the E3 gradient model (one seed, 1-flip polish only; 5 min each, 65 circuits). "Certified" means no better model exists within that radius.
2. **An imposed lower bound.** A valid bound from decomposition: OPT ≥ Σ_b OPT(block b) over a partition of the rows, because a model's errors on the whole data are the sum of its errors on the blocks. Blocks of 40 rows, chained by nearest neighbour so that similar rows share a block, are solved exactly (30 s each). Their sum is added as the constraint "errors ≥ LB" to a warm-started MIP (5 min), for the 10 small datasets (50 circuits).
3. **Cutoff tests.** A cold MIP with Cutoff = best known − 1 (20 min) for the 31 small-data circuits whose best known error (E2, E13, HiGHS, Gurobi) is non-zero and not proved optimal. "Infeasible" would prove the best known model optimal.

**Results.**
- **Local certificates.** Within radius 5, Gurobi finds a better model on **42 of 65** circuits (median gain 2 errors; up to 64 on ttt cl, 156 → 92, and 23 on soyb pdt). It certifies 10; 9 of these models have 0 errors, the other is lymp pdt (16 errors, also the best any method found). Within radius 20: 42 improved, 9 certified, all with 0 errors. The rest time out (36 and 51). So the single-seed 1-flip model is rarely even 5-flip optimal, which agrees with E13: richer moves fix most of it.
- **Imposed lower bound.** The decomposition bound is positive on 10 of 50 circuits, all on prtu and soyb, and beats the duplicate-row bound only on prtu pdt (17 against 15) and soyb pdt (8 against 2). The blocks themselves are easy (all proved on 48 of 50 circuits), but on the other datasets their optima are 0: every 40-row block is fitted perfectly. Imposed on the MIP, the bound proves no new optimum: the 16 proofs are all 0-error models, which need no bound. The final bound is higher than in the E3 run without it only on soyb pdt (8 against 2), and lower on prtu pdt and hepa pdt, where the 10-minute E3 run had branched further (it proved prtu pdt optimal at 43). Answer to the question: yes, a valid bound can be imposed, but the bounds that decomposition gives are far below the best models (e.g. prtu cl 15 against 34), so they do not close the gap.
- **Cutoff tests.** On 30 of 31 circuits Gurobi finds no model below the cutoff in 20 minutes and cannot prove that none exists. The exception: hecl rl-soft, where the best known model had 1 error and Gurobi finds and proves a **0-error** model (821 s). So the best known errors are not proved optimal, but a cold 20-minute MIP cannot beat them either.

**Findings.**
1. **Proving optimality is out of reach at this size** except where the answer is 0 or the instance is tiny. The LP relaxation, row decomposition and cutoff tests all give bounds near the trivial one.
2. **The MIP is a good local improver.** Restricted to a Hamming ball around the gradient model, it improves 42 of 65 models in 5 minutes; this is the same effect as Gurobi warm starts in E3 and E8.

### E11 — is the relaxation needed?

**Question.** With the same rounding and local search, does the gradient start matter, or would a cheap start do as well?

**Setup.** 65 circuits. Starts: gradient with 1,000, 100 and 10 epochs; the prototype initialisation without training; a random model. Seeds 0–9, and 0–99 for random. Each start gets the 1-flip polish ("polished") and then swap and permutation moves ("plus", 300 s). Best of 10 seeds per circuit.

| start | mean % train error, polished | plus | circuits ≤ gradient (plus) | median time, 10 seeds (s) |
| --- | ---: | ---: | ---: | ---: |
| gradient, 1,000 epochs | 6.40 | 6.07 | 65 | 47 |
| gradient, 100 epochs | 6.51 | **5.96** | 47 | 16 |
| gradient, 10 epochs | 7.90 | 6.79 | 32 | 25 |
| initialisation only | 8.93 | 7.69 | 24 | 11 |
| random | 7.83 | 7.06 | 23 | 0.4 |
| 100 random restarts | — | **5.57** | 41 | < gradient |

- Large datasets: random start + polish 5.83 % against 4.10 % from the gradient; with swap moves 5.41 % against 3.56 %.
- 100 random restarts take less time than the 10 gradient runs. With swap moves they are as good: 6.17 % against 6.82 % on small data (at least as good on 32 of 50), 3.59 % against 3.56 % on large data (9 of 15). The comparison is capped at 100 random seeds.

**Findings.**
1. **The gradient is the best single start,** especially on large data, where a random start ends 1.7 points worse after the same polish.
2. **100 epochs suffice.** They give the same final quality as 1,000 in a third of the time.
3. **The relaxation is not needed when restarts are cheap and the local search is strong.** 100 random restarts with swap moves match the gradient start. The relaxation's case therefore rests on scale (E9: one gradient run handles 10⁶ rows, where each random restart and local search also grows with N) and on the guarantees of T1 rounding, not on final training error at this data size.

### E12 and significance tests — size against accuracy

**Setup.** cl, rl and cl-soft with k ∈ {1, 2, 3, 5, 10}, 10-fold CV, 5 seeds, best seed per fold by training error. Literals are counted after removing patterns that never act on the training fold. Significance tests: Friedman with Nemenyi over datasets, Wilcoxon signed-rank with Holm correction, both in `relax/analysis/stats.py`.

| model | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cl: test acc / literals | 81.8 / 4.4 | 85.2 / 9.9 | 87.5 / 15.1 | 88.3 / 23.2 | 89.4 / 41.4 |
| rl | 83.0 / 5.2 | 86.6 / 9.9 | 87.7 / 13.8 | 88.0 / 21.1 | 88.6 / 39.3 |
| cl-soft (α-gates) | 87.9 / 21.2 | 88.4 / 38.4 | 88.6 / 53.5 | 89.6 / 74.1 | 89.6 / 107.4 |

Baselines for comparison: CORELS 86.9 / 4.5, checklist 87.0 / 8.1, BRS 90.0 / 12.0, RIPPER 90.5 / 16.3, CART-5 89.7 / 77.5.
- *Audit A7, how CART is counted.* CART's 77.5 counts literals along every root-to-leaf path, so shared tests count many times. As a tree it has 17.2 leaves = 16.2 internal tests.
- *Audit A7, how our models are counted.* Our CL and RL sizes count only rules that cover or decide a training row, but the deployed model keeps every rule, and a rule dead on the training data can still fire on test rows. These sizes are therefore lower bounds on the deployed model.
- *Effect.* LS-RL-CV's 14.1 literals are modestly below CART-5's 16.2 tests, not 5.5 times smaller.

**Findings.**
1. **Accuracy saturates at k ≈ 5.** Going from 5 to 10 terms adds about 1 point for cl and 0.6 for rl.
2. **On the accuracy/literals Pareto front are CORELS, the checklist, BRS, RIPPER, DiBRL (by accuracy) and our cl with k = 1 (by size).** At equal literals, RIPPER and BRS are 1–3 points more accurate than our plain circuits.
3. **α-gates buy accuracy at small k, at a cost in literals.** cl-soft with k = 1 (87.9 %) matches cl with k = 3–5, but a gate lists all its items, so it counts 21 literals.
4. **No accuracy difference is significant after correction.** Over 24 methods the Friedman test rejects equal ranks (p = 0.005), but every method is within the Nemenyi critical difference (10.1 ranks) of the best (DiBRL, average rank 7.1). Wilcoxon tests over the 13 datasets, Holm-corrected per gradient variant, find no significant difference between any gradient circuit and any baseline; the closest are the hybrid rl against RL-Net-5 (+2.5 points, p_Holm = 0.055) and cl-soft against imodels' greedy rule list (+5.2, p_Holm = 0.074). 13 datasets give these tests little power.
5. **E10's differences are not significant either:** exact against weighted threshold, cl +0.71 points (p = 0.15), rl +0.10 (p = 0.92); seed standard deviations do not differ (p ≥ 0.3).

### E13 — stronger local search

**Question.** Is the small-data gap to Gurobi (E2) due to the relaxation or to the 1-flip polish?

**Setup.** New moves in `relax/omegaps_relax/search.py`:
- swap: drop one item and add another in a pattern, all candidates at once;
- permutation: exchange two patterns (rule order matters in rule lists);
- iterated local search (ILS): perturb a few variables, re-optimise, keep the best.

65 circuits × {gradient, random} start × 10 seeds, 150 s per run in total. Best of 10 seeds.

**Results** (full table `summary/E13.md`):
- The best of the 20 ILS runs reaches **Gurobi's 20-minute error or better on 64 of 65 circuits**, and is strictly better on 31. *Audit:* this is best-of-20 against one solver run. A median single random run reaches it on 57 and a median gradient run on 51, after Gurobi's float objectives are rounded to integer errors (lymp RL 5.999999 and prtu CL 33.999997 are ties). The exception is soyb cl-soft (7 against Gurobi's proved 5).
- It reaches **20 of the 21 optima Gurobi proved**; the plain E2 pipeline reached 9.
- Examples: hecl rl-soft 17 → 1 (Gurobi 2), hecl cl-soft 19 → 1 (Gurobi 4), aust rl-soft 52 → 20 (Gurobi 41), ttt rl-soft 164 → 13 (Gurobi 97), mush rl 80 → 0 (Gurobi 3,696).
- Gradient start against random start (after ILS): gradient better or equal on 55 of 65. Random is better on 10, mostly α-gate rule lists on large data (krkp rl-soft 13 against 115).

**Findings.**
1. **The gap to Gurobi on small data was a local-search gap.** With richer moves the gradient pipeline matches a 20-minute MIP in 150 s on one core.
2. **Swap moves matter most for α-gates and rule lists,** where 1-flip moves cannot exchange an item without passing through a worse model.
3. ILS from a random start is a strong baseline in its own right (see E11).

### E14 — α-gates in concept learning against rule lists

**Question.** Why did α-gates help cl but not rl in E5?

**Setup.** CV, 5 seeds × 10 folds, cl and rl. Three variants:
- hard: itemset terms;
- soft: α-gates trained from scratch;
- soft_from_hard: the hard model turned into α-gates with α = |items| (the same function, checked), then the soft polish. Its training error can only go down.

| task | variant | train acc | test acc | literals | gates that are plain ANDs | training rows decided by a partial match |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cl | hard | 92.0 | 87.2 | 20.8 | — | — |
| cl | soft | 93.8 | 88.7 | 71.1 | 0.01 | 0.50 |
| cl | soft_from_hard | 93.5 | 88.4 | 23.2 | 0.64 | 0.24 |
| rl | hard | 90.3 | 86.2 | 15.1 | — | — |
| rl | soft | 91.9 | 87.5 | 48.9 | 0.02 | 0.75 |
| rl | soft_from_hard | 92.7 | 87.7 | 18.2 | 0.57 | 0.25 |

Started from the hard model, α-gates improve test accuracy on 8 of 13 datasets for cl (−1.1 points of test error) and on 9 of 13 for rl (−1.5).

**Findings.**
1. **α-gates help rule lists as well.** In E5 the rl-soft models were worse than rl because they were trained from scratch and polished with 1-flip moves only; started from the itemset model they are better than it on both training and test.
2. **From scratch, α-gates are large and rarely plain ANDs:** 3–4× the literals of an itemset model, and half (cl) or three quarters (rl) of the training rows are decided by a partial match. Started from the itemset model, most gates stay ANDs (57–64 %) and the model stays small (+2–3 literals).
3. **Recommended use:** train itemsets, convert to α-gates and polish. It keeps the model small and still gains 1–1.5 points.

### E9b — more patterns, then prune

**Question.** In E9 the gradient with k = 5 found the planted 5-term DNF only sometimes. Does overparameterising help?

**Setup.** E9's N axis (m = 50, planted 5 terms of 3 items, 5 % noise), N from 10³ to 10⁶, cl and rl, 3 seeds. Train K ∈ {5, 10, 20} patterns, then greedily drop the pattern whose removal raises the error least until 5 remain, polish, then swap moves.

**Results.** With K = 10 or 20, all 5 planted terms are recovered in every seed on 27 of 28 settings (N = 10⁴ rl, K = 10: 4.67 of 5), and the final error equals the planted model's error. With K = 5 directly, 11 of 14 settings miss a term in at least one seed (4.0–4.7 terms on average) and the error is 1.4–2.4× the planted error. Time grows with K: at N = 10⁶, 20–25 min for K = 5, 31–35 min for K = 10, 43–50 min for K = 20.

**Finding.** **Overparameterise, then prune.** Training twice as many patterns and pruning back recovers the planted model essentially always, at about 1.5× the time. This removes the main weakness found in E9.

### E7b — augmented Lagrangian and repair for min-size clustering

**Question.** E7's Lagrangian often ended infeasible for k = 5. Do an augmented Lagrangian or a repair step fix that?

**Setup.** The E7 settings (117), 5 seeds. Three methods:
- the E7 Lagrangian;
- an augmented Lagrangian on g = (s − size)/s, multiplier update every 25 epochs, penalty doubled when the violation does not halve, then T1 with the linearised objective;
- the Lagrangian followed by a repair step (drop items from too-small clusters until every cluster reaches the minimum size, then polish).

The augmented Lagrangian is also followed by the repair step if it ends infeasible.

**Results** (best of 5 seeds; `summary/E7B.md`):
- Lagrangian alone: feasible on 99 of 117 settings (desc k = 5: 8 of 13).
- With the repair step, both methods are feasible on 117 of 117.
- The augmented Lagrangian is feasible before repair on only 64 % of runs.
- Augmented Lagrangian against Lagrangian + repair, same settings: better 26, equal 54, worse 37. On the descriptive objective with k = 5 the repair route is clearly better (112.5 against 184.2 mean errors).
- Augmented Lagrangian against Gurobi: better 20, equal 35, worse 45 of 100.

**Finding.** **The repair step solves feasibility; the augmented Lagrangian does not add to it.** Use the plain Lagrangian, then repair and polish.

### E6b — DL8.5 over mined and gradient-learned itemsets

**Question.** E6 showed that DL8.5 over item pairs beats gradient itemset trees. What if DL8.5 chooses among itemsets learned by the gradient?

**Setup.** DL8.5 (optimal trees) whose node tests are:
- mined itemsets: 2–3 items, support ≥ 10 %, top 2,000 by information gain (`dl85-d2-mined3`);
- gradient itemsets: the patterns learned by pdt2, pdt3, cl and rl on the training fold, 5 seeds each (`dl85-d{2,3}-grad`), optionally with item pairs added (`-pairs`).

10-fold CV, same folds.

| method | train acc | test acc |
| --- | ---: | ---: |
| DL8.5 depth 2 (items) | 88.2 | 84.7 |
| pdt depth 2, gradient | 90.3 | 85.9 |
| DL8.5 depth 2 over gradient itemsets | 92.8 | 87.3 |
| DL8.5 depth 2, items + pairs | 91.5 | 87.6 |
| DL8.5 depth 2 over gradient itemsets + pairs | 92.9 | 87.7 |
| DL8.5 depth 2 over mined 2–3-itemsets | 92.1 | 88.2 |
| pdt depth 3, gradient | 92.5 | 87.8 |
| DL8.5 depth 3 (items) | 92.5 | 88.1 |
| DL8.5 depth 4 (items, E6) | 95.6 | 89.1 |
| **DL8.5 depth 3 over gradient itemsets** | **95.6** | **89.2** |

DL8.5 uses a gradient itemset in 75 % (depth 2) and 57 % (depth 3) of its internal nodes.

**Findings.**
1. **The hybrid works.** DL8.5 at depth 3 over gradient-learned itemsets has the highest test accuracy of all trees in E6 and E6b (89.2 %). That is a point above DL8.5 at depth 3 and level with DL8.5 at depth 4, which uses 13.2 internal nodes on average against at most 7 at depth 3. Its training accuracy equals depth-4 DL8.5's.
2. **The gradient supplies better candidate tests than single items,** and DL8.5 supplies the optimal tree structure that the gradient pdt lacks. At depth 2 the hybrid beats the gradient pdt by 1.4 points.
3. **At depth 2, mined 2–3-itemsets are as good or better** (88.2 % against 87.3–87.7 %), at the cost of a mining step and a 2,000-test candidate set; the gradient supplies 15–87 distinct tests per fold (median 50).

### E6c — controls for the hybrid trees

**Question.** E6b's hybrid (DL8.5 depth 3 over items + gradient itemsets G) is a point above DL8.5 over items. Does that gain need the *gradient* itemsets, or would any conjunctive candidates of the same number do?

**Setup.** Same folds. Per fold, DL8.5 depth 3 (600 s) over the items plus: `grad` = G (itemsets of ≥ 2 items covering ≥ 1 training row; median 38.5 per fold, 10–79); `ig3-topG` / `ig10-topG` = the |G| mined 2–3-itemsets with the highest information gain at support ≥ 3 % / 10 %; `random-G` = |G| random itemsets with the sizes of G; `mined3-all` = all mined 2–3-itemsets at 10 %, top 2,000 (E6b's depth-2 control, now at depth 3); `items` = nothing added. Driver `relax/e6c_controls.py`, summary `summary/E6C.md`. (The random control first looped forever on audi, whose gradient itemsets reach 20+ items that a random itemset almost never covers; it now falls back to a random subset of a training row after 1,000 rejections, which the other 12 datasets never needed.)

**Results** (mean test accuracy over 13 datasets; per dataset in `summary/E6C.md`):

| extra node tests | test acc | train acc | literals in node tests | share of nodes testing an itemset |
| --- | ---: | ---: | ---: | ---: |
| none (items) | 88.14 | 92.5 | 6.4 | — |
| random, same sizes as G | 88.20 | 92.8 | 9.9 | 12 % |
| **gradient itemsets G** | **89.18** | **95.6** | 26.5 | 57 % |
| top-gain mined, support 10 % | 89.70 | 94.0 | 10.2 | 35 % |
| top-gain mined, support 3 % | **89.85** | 94.2 | 10.5 | 38 % |
| all mined at 10 % (2,000) | 89.59 | 95.4 | 13.6 | 62 % |

- Gradient against items: +1.04 points (fold-level Wilcoxon p = 0.011); against random itemsets: +0.98 (fold-level p = 0.001). Over the 13 dataset means neither is significant (p = 0.62 and 0.27).
- Gradient against the same number of mined itemsets: −0.67 (3 %) and −0.52 (10 %) points, 6 wins and 6 losses each, p = 0.62 and 0.68.
- The gradient is clearly ahead on krkp (98.4 against 94.6–95.2) and ahead or level on ttt, soyb and spli. It is clearly behind on lymp (78.3 against 87.2) and prtu (82.2 against 85.4–86.3).
- `mined3-all` timed out on 87 of 130 folds, so its trees are the best found in 600 s.

**Findings.**
1. **The gain is real but not specific to the gradient.** Learned itemsets beat items alone and random itemsets, but a cheap top-gain miner at the same budget does as well. This matches the 4-dataset check in the positioning note.
2. **Gradient itemsets overfit small data.** They give the highest training accuracy and the largest trees (26.5 literals against 10.5); the losses are on the small datasets lymp and prtu, the wins on large ones (krkp, spli). E6d tests minimum leaf support as a remedy.
3. **The hybrid's case therefore rests on what mining cannot do** (many items, m-of-n tests) and on the guarantee; E6d runs those experiments.

### E6d — positioning experiments for the hybrid trees

**Question.** The experiments that the positioning note (FRINGE, Cheng et al., DL8, McTavish et al.) calls for: does the hybrid beat FRINGE and MMRFS at the same budget; does its training-error guarantee hold; do learned m-of-n gates help as tests; do minimum leaf support, circuit bounds or duplicate-column removal help?

**Setup.** Same folds; G = the E6c gradient itemsets of each fold; DL8.5 depth 3 (600 s) unless stated, depths 4–5 at 1,800 s. Driver `relax/e6d_positioning.py`, summary `relax/analysis/e6d_summary.py` → `summary/E6D.md`, `summary/e6d_folds.csv`. Stage 1 retrains the k = 5 cl and rl circuits (itemset and α-gate, 5 seeds) to get their training errors and α-gates (spli needed a second run: 3.4 h per fold).
- **FRINGE** (new feature = parent test ∧ grandparent test, with signs, for each positive leaf at depth ≥ 2, up to |G| features or 10 rounds): proposer DL8.5 depth 3 or fully grown CART, final tree DL8.5 depth 3; and the original, CART throughout.
- **MMRFS** (Cheng et al. 2007): support from the information-gain bound with a target gain of half the best item's (clipped to 1–10 %), then relevance minus redundancy with coverage 3, cut at |G|.
- **Guarantee:** depth 5 over items + G′ (G′ = G plus the circuits' own patterns) against the best k = 5 circuit's training errors.
- **m-of-n gates:** each α-gate of the α-gate circuits becomes a column (count of its items ≥ α).
- **Minimum leaf support** 5 and 10. **Upper bound** `max_error` = best circuit errors + 1 (pydl85 takes no lower bounds per subproblem). **Duplicate columns** (identical training cover) removed, and implied tests counted.

**Results** (mean test accuracy over 13 datasets, depth 3):

| node tests | test acc | train acc | literals |
| --- | ---: | ---: | ---: |
| items only | 88.1 | 92.5 | 6.4 |
| + random itemsets (E6c) | 88.2 | 92.8 | 9.9 |
| + FRINGE, CART proposer | 88.5 | 93.4 | 9.3 |
| + FRINGE, DL8.5 proposer | 88.6 | 94.0 | 11.9 |
| + gradient itemsets G | 89.2 | 95.6 | 26.5 |
| + top-gain mined, 3 % (E6c) | 89.9 | 94.2 | 10.5 |
| + learned m-of-n gates | 89.9 | 96.3 | 70.6 |
| + MMRFS itemsets | 90.1 | 95.0 | 11.9 |
| **+ G and m-of-n gates** | **90.5** | 96.9 | 61.1 |
| FRINGE as published (CART, depth unbounded) | 89.6 | 99.6 | 58.5 |

- G against FRINGE: +0.6 (DL8.5 proposer, fold-level p = 0.010) and +0.7 (CART proposer, p = 0.07). G against MMRFS: −0.9 (p = 0.73).
- G + m-of-n gates against G: +1.4 (fold-level p = 0.009); against top-gain mining +0.7 (fold-level p = 0.048, dataset-level 0.57); against MMRFS +0.5 (fold-level p = 0.09). m-of-n gates fill 35 % of its nodes. Gains on ttt (69.7 items → 80.0 G → 87.3) and hepa (75.2 → 84.6); losses on lymp and prtu.
- Depth: items + G gives 89.2 / 89.7 / 88.4 % at depth 3 / 4 / 5, items alone 88.1 / 89.2 / 87.6 %. spli times out at depth 4 and 5 on every fold (its depth-5 trees fall to 82–84 %), aust at depth 5.
- **Guarantee:** at depth 5 the tree has no more training errors than the best circuit on 122 of 130 folds (mean 4.0 against 37.5 on the 12 datasets without spli; 57 % of trees at 0). The 8 exceptions are spli folds that timed out (440 against 269 errors). With the circuit's error as upper bound the solver returns no tree on those folds. *Audit A5:* compare on matched folds. On the 122 folds where both runs return a tree, test accuracy is 88.65 % without the cutoff and 88.64 % with it (121 ties). The unconditional means in `summary/E6D.md` mix tree quality with coverage, because the 8 missing folds are all spli (84.1 % unrestricted). The cutoff is an incumbent bound, not a warm start. Same for α-gate circuits with m-of-n columns: 120 of 130 found, all within the bound (spli: none found).
- **Minimum leaf support** 1 / 5 / 10: 89.2 / 89.1 / 88.5 % for items + G, 88.1 / 88.7 / 88.8 % for items.
- **Upper bound:** no speed-up (median time ratio 1.00 at depth 4 and 5). **Duplicate columns:** 10.8 removed per fold, explored lattice −5 % at depth 4, time unchanged (ratio 0.99). No learned tree contains a test implied by an ancestor (0 of 5,292 tests at depth 3–5).

**Findings.**
1. **The hybrid's distinct contribution is m-of-n tests.** With them it gives the best trees (90.5 % at depth 3, above items or itemsets at depth 4).
   - *Audit A4:* the feature pools are not matched. grad-mofn-d3 adds G′ (G plus separately trained hard circuit patterns, AND gates included) and M, and its hard pool is larger on 58 of 130 folds.
   - On the 72 folds with an unchanged hard pool the gain is still +2.35 points (descriptive).
   - At the dataset level none of these gains is significant (p = 0.57 against top-gain, 0.15 against G).
   - F7 is the controlled version: equal literal limits and matched families. There m-of-n trees tie item trees. With itemsets alone it beats FRINGE but is only level with MMRFS and top-gain mining.
2. **The guarantee holds but is loose,** and it is about existence: a timed-out search can miss it unless the circuit's error is passed as a bound.
3. **Neither minimum leaf support nor circuit bounds nor duplicate removal changes much** at depth ≤ 5 on these datasets. The m-of-n trees are large (61 literals), so a size penalty on the m-of-n tests is the next step.

### E5b and E5c — more baselines from the literature

**Setup.** Same folds as E5.
- **Predictive checklists** (Zhang et al. 2021): the authors' MIP (0-1 loss, at most 10 items, any threshold M), solved by CBC through python-mip in 10 minutes per fold (CPLEX is not available). A checklist is one m-of-n gate over positive items, the same model class as one α-gate.
- **Logic of Hypotheses** (Bizzaro et al., KR 2026): the authors' `AndOrModel` as a DNF of 5 or 64 terms. Fixed hyperparameters: the median of the authors' tuned DNF configurations; no per-dataset tuning.
- **DiBRL** (Xue et al., PAKDD 2026): no public code, so our reimplementation of the paper's section 3 (`fit_dibrl`). One logic layer of 32 AND + 32 OR units (and 8 + 8), the paper's masks and margin-modulated output, straight-through hardening, LDAM loss with deferred re-weighting. Predictions use the hardened rules only.
- **RuleNaps** (Paulus et al., KDD 2026): the authors' code. It is an unsupervised association-rule miner; we add the label as two items and use the rules whose consequent is a label item.

**Results** (mean test accuracy over 13 datasets; per-dataset table in `summary/E5B.md` and `summary/E5.md`):

| method | mean test acc | literals |
| --- | ---: | ---: |
| DiBRL, 32 + 32 units (our reimplementation) | **91.1** | 2,199 |
| RIPPER (E5) | 90.5 | 16 |
| grad exact cl-soft (E5) | 89.3 | — |
| DiBRL, 8 + 8 units | 87.4 | 680 |
| checklist MIP | 87.0 | 8 |
| Logic of Hypotheses, 5 terms | 84.8 | — |
| Logic of Hypotheses, 64 terms | 85.8 | — |

- **Checklist against one α-gate** (gradient, k = 1, same model class): 88.0 % against 87.0 %; the α-gate is better on 8 datasets and worse on 5. The checklist MIP is proved optimal on 33 of 125 folds within 10 minutes. On spli CBC finds no feasible checklist within the time limit on 5 of 10 folds; its spli accuracy is the mean of the other 5. (python-mip's progress callback crashed CBC on hepa, lymp, spli, hecl and vote; those folds were rerun with the progress log off.)
- **Logic of Hypotheses.** A first run with negations enabled collapsed to a constant prediction (≈ 50 %) on krkp, mush, aust and spli; the authors' reported runs use no negations, and our binarisation already contains each item's complement. Without negations LoH reaches 84.8 % (5 terms) and 85.8 % (64 terms). It is close to the other learners on 12 datasets but stays at 59–60 % on spli (287 items), where per-dataset tuning, which we did not do, is probably needed. The negation runs are kept as `loh5-neg` / `loh64-neg`.
- **RuleNaps** is not in the table: it produced no usable rule (next subsection).

**Findings.**
1. **An α-gate learned by gradient matches the checklist MIP** on the checklist's own model class, in seconds instead of up to 10 minutes per fold.
2. **DiBRL with 64 units is the most accurate method,** but its rule set is two orders of magnitude larger than RIPPER's or ours (2,199 literals). At 8 + 8 units (680 literals) it falls to 87.4 %, below our 5-term circuits. None of these differences is significant after correction.
3. **The two differentiable DNF learners we could run (LoH, DiBRL-8) are 1–4 points below our 5-term circuits** at comparable or larger size; LoH with untuned hyperparameters fails on spli.


### E5c-R — RuleNaps: what we tried, and why it is left out

**What RuleNaps is.** RuleNaps (Paulus, Fischer and Vreeken, KDD 2026) is a differentiable miner of association rules X → Y: an autoencoder-style network whose sparse weights are read off as rules that summarise the data. It is **unsupervised**: there is no target and no loss on a class. To use it as a classifier we add the label as two items (y = 1, y = 0) and keep the rules whose consequent is a label item (class-association rules); a row gets the class of its most confident firing rule, the majority class if none fires (`rulenaps-car` in `e5_baselines.py`). This is our adaptation, not a use the authors propose.

**What we ran** (authors' code, github s8lu/rulenaps, tag KDD = main e8f1d49):
1. **All 13 CP4IM datasets, trained on the whole data**, dense (all items) and with a **sparse binarization** (only items of support ≤ ½; each dropped item is a function of the kept ones on all 13 datasets, so it loses no information, and the density falls from 18–50 % to 7–33 %). Three settings: the authors' experiment configuration (`experiments.py` BASE_PARAMETERS: loss v2, ψ = ½, decay 0.3/0.5, lr 10⁻³, 50 epochs), their tuned parameters for synthetic setting 1, and no regularisation at all (lr 10⁻², 50 epochs). Script `relax/analysis/rulenaps_cp4im.py`, table `summary/e5c_rulenaps.csv`.
2. **Earlier probes** on hepa, vote, krkp, audi and mush: `main.py`'s defaults, ψ ∈ {½, 0.2, 0.05}, weaker decays (0.01–0.05), 20–200 epochs.
3. **A planted test** (5,000 × 100, density 3 %, three planted rules plus a label rule {30, 31} → y).
4. **The authors' own benchmark**: their experiment 1 data (1,000 × 1,000, 200 planted rules, confidence 1.0) with their tuned parameters (`relax/analysis/rulenaps_sanity.py`).
5. **The full CV classifier** (inner 80/20 selection over three settings) on hepa and krkp fold 0.

**Results.**

| binarization | setting | datasets with ≥ 1 rule | rules (13 datasets) | rules mentioning the label | class rules (non-empty body → label) |
| --- | --- | ---: | ---: | ---: | ---: |
| dense | authors' experiments | 0 | 0 | 0 | 0 |
| dense | authors' tuned | 0 | 0 | 0 | 0 |
| dense | no regularisation | 7 | 114 | 0 | 0 |
| sparse | authors' experiments | 0 | 0 | 0 | 0 |
| sparse | authors' tuned | 0 | 0 | 0 | 0 |
| sparse | no regularisation | 4 | 9 | 1 | 0 |

- With the authors' settings RuleNaps extracts **no rule at all on any dataset**, dense or sparse.
- Without regularisation it finds rules on 7 datasets, but most are empty-body rules "∅ → frequent item" (20 of the 25 we inspected; on krkp 23 copies of the same one). The single rule that mentions the label (mush, sparse) is "∅ → y = 0", the class prior.
- **The sparse binarization made it worse, not better:** 9 rules on 4 datasets against 114 on 7, and still no class rule.
- The earlier probes (2.) gave the same picture: no rule with the label as consequent in any setting.
- On the planted test (3.), the permissive settings returned 5–12 rules, mostly empty-body or one-item rules, with no planted rule among those we printed (the first 6 per run); the authors' settings returned none.
- **On the authors' own benchmark (4.) it recovered 0 of the 200 planted rules**; its largest encoder weight stayed at 0.036 against the extraction threshold of 0.2.
- As a classifier (5.) it therefore falls back to the majority class: 52.2 % test accuracy on krkp fold 0, where most other methods reach 90–99 %.

**Caveat.** The repository has no `requirements.txt`, and we had to patch one NumPy-2 incompatibility in its data generator. A library-version difference (we used torch 2.16, NumPy 2.5, Python 3.12) could explain the failure on the authors' own benchmark, and we did not contact the authors. The conclusion about classification does not depend on this: even a working RuleNaps is an unsupervised summariser that is not trained to predict the class.

**Decision.** RuleNaps is left out of E5 and of the significance tests.

**Sentence for the paper** (related work or baselines):

> We also considered RuleNaps (Paulus et al., 2026), a differentiable miner of association rules. It is unsupervised: it summarises the data with rules X → Y and has no notion of a target, so a classifier can only be assembled from the rules whose consequent happens to be the class. In our experiments the published implementation, run with the authors' settings on our 13 benchmarks, extracted no rule at all, with the dense or with a sparse binarization; without regularisation it produced only rules that do not involve the class; and on the authors' own synthetic benchmark it recovered none of the 200 planted rules in our environment. We therefore do not include it as a baseline.

### E10h — the hybrid relaxation on held-out data

**Setup.** As E10 (13 datasets, cl and rl, 10 seeds × 10 folds): weighted threshold for the first 70 % of the epochs, then exact, then T1 and polish.

**Results.** Hybrid against exact: cl −0.14 points (p = 0.74), rl −0.03 (p = 0.87). Hybrid against weighted threshold: cl **+0.57** (10 wins, 1 loss, p = 0.004; fold level p = 0.003), rl +0.07 (p = 0.97). Seed variance does not differ.

**Finding.** The hybrid's training-error advantage (E1) does not carry over to test accuracy against the exact relaxation; both beat the weighted threshold for concept learning.

---

## Memorandum experiments (X1–X9)

These experiments answer the memorandum of changes (`ijcaidefi/`, Dec 2026). Every run uses the new bit-parallel local search in Rust (`src/solvers/local_search.rs`, binary `omegaps-ls`). It has moves for CL, RL, PDT, CL-α and RL-α: flips, item swaps, α changes with item moves, rule and test permutations, iterated local search (ILS), and Rückert–Kramer moves. Every move's predicted change in error is checked against a recount in the unit test `deltas_are_exact`. As a cross-check, `relax/x0_ls_check.py` ran 468 local-search runs; their errors match the Python loss, `omegaps eval` and the JSON round trip on all 468. Sections are added here as each experiment finishes; the full tables are in `summary/X1.md` … `summary/X9.md`.

| # | Question | Runs | Status | Main finding |
| --- | --- | --- | --- | --- |
| X1 | Does the gradient buy anything at scale? | 1,684 (planted 1e3–1e6 rows, independent and correlated items; 6 real sets, 8e4–8e5 rows; 10 seeds) | Done | At the same local-search budget B (the gradient pipelines get their fit on top; audit A8), random start + local search ties the gradient pipelines on 34 of 38 configurations (better on 3, worse on 1). It reaches the planted error 4–280× sooner: at 10⁶ rows, 2 s against 553 s (CL) and 23 s against 772 s (RL). Test errors on real data agree within 0.17 points. The 2,000-row subsample is worse on 22 of 36 configurations (p = 7e-5); greedy is worse on all 38 |
| X2 | What makes the search work: starts or moves? | 65 circuits × 10 seeds × 4 starts × 3–4 move sets (9,360 runs, 150 s each) | Done | Random, prototype and weighted-threshold starts tie under every move set (sign tests p ≥ 0.34). *Audit correction:* the gradient start did not respect the budget. On 10 α circuits of the five largest datasets it took 150–2,500 s before local search began. At a strict 150 s, on the 55 circuits where every gradient run started in time, it ties random (1 / 52 / 2 with full moves, 3 / 50 / 2 with swaps). On the other 10 it ends worse than random even with the extra time (the earlier "12 losses, p = 0.003" mixed the two). Swaps help on α circuits (13 wins, 13 ties of 26) and hardly elsewhere (3 of 39, p = 0.25). Plain flips beat Rückert–Kramer exactly as often as the full move set does (23 of 39 itemset circuits, no loss), so the win comes from best-improvement descent with restarts, not from swaps. On k-term DNF, their own problem, it is only 4 wins and 9 ties (p = 0.12; see F2). The α-gate results are revised by F1 (gate restarts). X2 improves the best known error (E13, Gurobi) on 13 circuits and misses it on 1 (soyb cl-α, 6 against a proved 5) |
| X3 | Is "MIP stalls" fair? MIPs from a greedy warm start | 65 circuits × HiGHS (1 h) and Gurobi (20 min, 16 threads); E9 data 10³–10⁶ rows × CL/RL × 3 seeds, Gurobi cold/warm and HiGHS, 600 s | Done | From greedy, Gurobi reaches the local-search optimum on 35 of 65 circuits (HiGHS 25) and proves 22, but stays far off on large and α circuits (spli RL-α 574 against 38). On E9 data neither improves the warm start beyond 10⁴ rows (HiGHS reaches 5–6 % CL up to 10⁴); all MIP bounds are 0; Gurobi runs out of memory (96 GB) presolving 10⁶ rows; HiGHS ignores its time limit at 10⁵ |
| X4 | Does better optimisation generalise? | 13 CP4IM × 10 folds × 5 families × fixed/CV, + one α-gate (780 jobs) | Done | With inner-CV size and λ, local-search rule models reach 90.4–90.6 % (RIPPER 90.5, BRS 90.0, CART-5 89.7, E5 gradient 88.5–89.3, omegaps MIP 78–79). ls-rl-α-cv has the best Friedman rank (9.42); nothing among the top methods differs significantly. Inner CV gains 0.5–1.6 points and cuts literals (RL 20 → 14). The α-gate matches the checklist at ≤ 10 items: 87.6 against 87.0 % on the 125 folds where the checklist MIP returned a model (87.7 unmatched), with 5.6 against 8.2 literals. At fixed k, local search adds only 0.3–1.4 points over the untuned E5 gradient models, and gates add no accuracy once k is tuned |
| X5 | Representation or search? (E4 with local search) | 2,700 runs + 450 equal-time α-gate runs | Done | The representation gap stays: on balanced concepts the α-gate beats the best DNF by 1–7 points under local search too, and cube search confirms E4T. Local search learns better DNFs (n = 6 test error 0.25 % against 2.8 %), X5 recovered the planted wide α-gate less often than the gradient (0.37 against 0.53), but this was a restart flaw: with gate-kick restarts the memo's pilot recovers 140 of 140 balanced gates against the gradient's 121 (F1 reruns it) |
| X6 | Statistical power: 37 datasets for E14 and E6d | 24 new OpenML sets + 13 CP4IM; E14 (2 tasks × 3 variants × 5 seeds × 10 folds) and E6d trees (5 configs × 10 folds); 18 numeric sets rerun with train-only binning (audit) | Done | Significant at the dataset level, also after the audit rerun and with monks counted once: α-gates from itemsets +1.4 (CL, 24/6/7, p < 0.001) and +1.6 (RL, 27/3/7); depth-3 trees with m-of-n tests +3.0–3.2 (p ≤ 0.005, P_better ≥ 0.96). Gradient-itemset trees +1.0, no longer significant (p = 0.056). At fixed k / depth only, with more literals; F7 removes the gains at equal size |
| X7 | MDL rule lists (Prop. 4 lifting) against DS 2018 greedy and B&B | 14 datasets × 6 methods (350 runs) | Done | Local search on the refitted code length reaches the best list on 12/14 sets, against 5–7 for greedy and B&B (110–129 excess bits; mush 856 → 168). The lifted chain T1 ≤ F holds everywhere, but the lifted start ties a random start. *Audit A9:* over the same mined candidates local search still beats B&B on 6 of 14 sets and never loses (−63 to −75 bits on average); the wider language adds 29–46 bits more |
| X8 | CNF, scoring systems, learned thresholds | 400 (dataset, fold) jobs | Done | CNF = DNF accuracy (89.0 against 89.2). Scoring systems 88.3 % with 9 items, +1.1 over a 0/1 gate and +4.9 over rounded LR. Learned thresholds +1.6 over quintile items, at or above CART-3/5. T1 ≤ F in all 400 gradient runs |
| X9 | Column-generation LP lower bound, 0-1 loss | 13 CP4IM × K ∈ {3, 5, 10} × agg/disagg (78 runs, ≤ 4 h) | Done (disagg rerun after a second pricing fix) | Every bound from the fixed driver, which passes the brute-force check (0 violations on 603 tiny instances; the old driver certified 15 bounds above the optimum). K = 5: non-zero on 8 of 13 sets, above Gurobi's global bound on 7 (spli 219 / 492, soyb 12 / 16, ttt 33 / 92, vote 5 / 7); K = 3 proves vote optimal (11). Weakens with K; no convergence in 4 h on audi, aust, hecl, krkp |
| F1 | Gate-kick restarts (memo 2) | X5 α arm (450 runs) + 26 X2 α circuits (3,120 runs) | Done | Planted gates recovered: 349/450 (all 225 balanced) against 237 for the gradient and 166 for X5. On X2 α circuits better than X2 on 8–13 of 26 per cell, worse on ≤ 2; new bests spli CL-α 96 → 56, spli RL-α 38 → 23, aust 14 → 6 / 11 → 5, soyb CL-α = proved 5 |
| F2 | Fair Rückert–Kramer comparison on k-term DNF (memo 2) | 13 CP4IM × 10 seeds + 240 planted instances, 4 methods, tuned RK noise, equal restarts | Done | Real data: ours ties tuned RK on 9 sets and beats it on 4, never loses (per seed 36/94/0). Noise-free planted DNFs: RK solves 230/240 against our 147/240, 100–1,000× faster; with 10 long terms ours solves none at N ≥ 400. Two regimes: descent wins on noisy real data, the walk on consistent planted DNFs (F5 tests a hybrid) |
| F3 | Escaping traps (memo 2) | 6 X1 configs × 5 variants × 10 seeds; 9 α circuits × 4 variants × 10 seeds | Done | On X1, subsample-then-polish beats base on 35 of 60 (configuration, seed) pairs, loses 13 (p = 0.002); kick2 fixes poker RL k = 5 (9/10 seeds at 45.52 %, base 0/10). On α circuits wider kicks solve ttt RL-α (10/10 at 13) but hurt spli/aust: no universal setting |
| F4 | X8 at equal time (memo 2) | 400 (dataset, fold) jobs; every method gets the gradient variant's time | Done | The gradient variants' 0.4–0.6 point X8 lead was extra time. At equal time every difference is within the 1-point ROPE (cnf +0.55, thresholds +0.20, scoring −0.16 against local search with gate kicks), none significant. Thresholds still beat quintile items (+1.95, p_Holm = 0.049) |
| F5 | One search for both regimes: hybrids of descent and RK's walk (memo 3) | F2 again (390 real + 240 planted, 6 methods), X2 budget (390 × 6), X1 configurations (760 runs) | Done | The portfolio (time slices of an RK walk and the ILS, rotating noise) is never clearly worse than the better parent: real 0 / 39 / 0 circuits, X2 budget 0 / 38 / 1, planted 227 of 240 against RK's 229 and descent's 145 (per instance 7 / 228 / 5); X1 3 / 30 / 5 configurations, losses ≤ 0.1 %, and it escapes the poker RL trap (−4 %). Rotating noise = tuned noise. Interleaved hybrids (H1, H2) each fail one regime |
| F6 | The gradient's best chance: hard planted DNFs up to 10⁶ rows (memo 3) | 2 families (10 terms of 8–10 items) × 6 N (3,200 to 10⁶) × noise 0 / 5 % × 5 instances; grad-k, grad-2k (pruned), hybrid, descent at equal CPU time | Done | Hybrid reaches the planted error on 120 of 120, grad-2k 111, grad-k 15, descent 0. Per instance the hybrid ties or beats grad-2k (9 / 111 / 0) and is several times faster (10⁶ rows: 54–389 s against 775–1,070 s). The relaxation beats only the descent alone |
| F7 | Gates against itemsets at equal size, tuned k / λ (memo 3) | 37 datasets: rule circuits (4 families × 10 folds, one grid, inner CV; 1,480 jobs) and DL8.5 trees under shared literal limits L ∈ {7, 15, 31} (370 jobs); 18 numeric X6 sets rerun with train-only binning (audit) | Done | Trees: m-of-n tests tie items under every limit (Δ +0.3 to +1.2, medians 0, P(ROPE) ≥ 0.99). Tuned rules: RL gates no significant gain (+1.4, p = 0.07, median +0.2); CL gates +2.2 (p = 0.012) but median +0.1, over twice the literals, driven by threshold concepts (monks2 +28, balance +15). Gates may claim representation, not accuracy |
| F8 | Search in the space of m-of-n gates: RK's walk extended to α-gates, and DNF search over gates then tightening (`f8_gates.patch`) | 240 planted-gate instances, 26 α circuits × 10 seeds, the 240 F2 DNFs, 39 CP4IM itemset circuits × 10 seeds (1,130 jobs) | Done | Negative on both. The gate walk loses to gate restarts on planted gates (107 against 118 of 240 at the planted error; per instance 34 / 99 / 107) and ties on α circuits (3 / 21 / 2). Gate space never beats the hybrid on planted DNFs (166 and 192 against 229 of 240) and ties it on real circuits (1 / 37 / 1) |
| F9 | BoolXAI (Rosenberg et al. 2023) as a baseline | F7 protocol on 37 datasets (370 jobs, tuned complexity and penalty); training error after 150 s and 1,500 s on 13 CP4IM sets (299 runs) | Done | Accuracy: tuned CL gates +2.6 (22 / 3 / 12, p = 0.009), RL gates +2.9 (p = 0.024); itemset circuits tie it (+0.4, +1.5, p ≥ 0.37), at 3× its literals (4.6). Search: our 5-gate circuits reach lower training error on 12 of 13 sets (tie zoo) and still 11 of 13 against BoolXAI at 10× the time (spli 61 against 330, krkp 23 against 180). Under F7's literal limits 7 / 15 / 31 (370 more jobs) BoolXAI ties every tree family (m-of-n trees +1.7 at L = 31, p_Holm 0.21) |
| F10 | BoolXAI against our search under the same total-literal limit (new `--max-total` in the Rust search) | 13 CP4IM × L ∈ {5, 10, 15, 20, 30, 50} × 10 seeds, 150 s each: our CL gates and itemsets (k = 5), BoolXAI native and Or/And/AtLeast (780 jobs) | Done | From 10 literals up, our gate circuits reach lower training error on 11–12 of 13 sets at every limit, never worse (p ≤ 0.001; per run 605 / 98 / 77 against native). At 5 literals BoolXAI ties our gates and beats our itemset DNF (11 of 13): negated literals and its operators buy more per literal. BoolXAI never uses more than 5–9 literals |
| F11 | Local-MIP (Lin et al., CP 2024) on the 65 X3 MIPs; Gurobi at our budget | 65 MIPs (written by Gurobi, with the completed greedy start) × cold / warm 150 s (5 seeds) / warm 1,200 s, one core (715 runs); Gurobi from greedy, 150 s, 1 thread (65) | Done | Local-MIP never beats our 150 s search on any circuit; it reaches it on 12 (cold), 16 (warm) and 20 (warm, 20 min) of 65. Gurobi at our budget: also never better, reaches it on 20 (35 with 20 min × 16 threads). At equal budget the two MIP solvers tie (12 / 31 / 22) |
| F12 | Dash et al. (2018) column generation as a heuristic under F10's limits | 13 CP4IM × 6 limits: Hamming-loss LP master with the literal bound, AIX360 beam-search pricing, exact final IP (HiGHS), 150 s (78 runs); our itemset search choosing k ∈ {2, 3, 5, 8, 10} in the same 150 s, 10 seeds (780) | Done | Ours better in 35 of 78 (dataset, limit) cells, equal in 38, worse in 5 (spli at L ≥ 20, where 10 terms are too few; vote and soyb once each). Our gate circuits: 50 / 25 / 3. With k fixed at 5, itemsets lose 19 / 24 / 35 (too few terms at large L); with k = L our CL search fails (all-positive plateau) |
| F13 | Our search from the empty model at k = L (F12's setting); the time question | 13 CP4IM × 6 limits × 10 seeds, CL, k = L, `--max-total L`, empty start, ILS and portfolio arms, 150 s each, error traced at 2 s, 20 s, 150 s and at BRCG's time (1,560 runs) | Done | Fixes F12's failure (73 / 4 / 1 against the random start) and converges in under 2 s, then stalls. At BRCG's time it ties BRCG (27 / 33 / 18); it loses to choosing k ≤ 10 (11 / 34 / 33) except on spli. As a sixth setting beside k ≤ 10 (kbest6, run as one method): 38 / 37 / 3 against BRCG at 150 s, 37 / 37 / 4 at 2 s |
| F14 | Our error after 2 s, the time BRCG takes | F12's arms (gates k = 5, itemsets k = 5, best k ≤ 10) rerun at 2 s and at BRCG's own time per cell, 78 cells × 10 seeds (4,680 runs); F13 from its traces | Done | At 2 s, gates beat BRCG 48 / 26 / 4 and the best-k DNF 32 / 41 / 5, within a few cells of 150 s (50 / 25 / 3 and 35 / 38 / 5). Over datasets the DNF is lower on 8, higher on 1 at 2 s (p = 0.09). The draft's p = 0.019 at 150 s does not reproduce (0.042 two-sided, 0.021 one-sided) |
| Audit | External reproducibility audit (28 Dec 2026) | 11 major + 6 engineering findings | Done: fixes, recomputations and reruns (A3: X6, F7, F4 thresholds on the 18 numeric X6 sets with train-only binning; A9: X7 on common candidates) | Core maths and evaluators confirmed; no conclusion changes. X2's gradient-start loss was a budget overrun (strict 150 s: 1 / 52 / 2 on 55 circuits). E5 / E6 accuracies −0.1 point. Train-only binning moves X6 / F7 / F4 by ≤ 0.3 points (gradient-itemset trees lose significance). X7's margin is mostly search, not language. See "Audit of 28 December 2026" |

### X1 — gradient against local search at scale (equal CPU time)

**Question.** Does the gradient buy anything at scale, once a strong local search runs in the same code base, on one core, for the same CPU time?

**Setup** (`relax/x1_scale.py`, `relax/x1_data.py`).
- *Planted data.* The E9 generator: m = 50 independent items, a 5-term DNF, 5 % noise, N from 10³ to 10⁶. A new correlated generator: m = 100 items in 10 blocks (Gaussian copula, ρ = 0.6), a 5-term DNF of 4 items per term, N from 10⁴ to 10⁶.
- *Real data.* Six OpenML sets with 8·10⁴ to 8·10⁵ training rows: census, diabetes, covtype, airlines, poker and higgs. They are binarised like CP4IM and split 80/20. k is 5 and 10.
- *Tasks and seeds.* CL and RL, 10 seeds each.
- *Budget B.* 60 s up to 10³ rows, 120 s up to 10⁴, 600 s up to 2·10⁵, 1,800 s above.
- *Methods.*
  - grad_full: the E9 pipeline (full-batch Adam, 1,000 epochs), rounding at ½, 1-flip descent, then B more seconds of ILS.
  - grad_mb: mini-batch Adam for B/2, then descent and ILS until B.
  - rand_ls: random start, then ILS with all moves for B.
  - sub2k: ILS on 2,000 random rows, then the model is scored and descended on the full data.
  - greedy: the omegaps greedy.
- *Measures.* err@B is the best training error by CPU time B; the gradient's time counts.
  - *Audit A8:* the gradient's epoch CPU time counts, but its initialisation and checkpoint evaluation do not. grad_full's final model also has B seconds of ILS after its fit. So the final-error tie is at an equal search budget, not equal total time, which favours the gradient.
  - Held-out accuracy is scored on the final model, not at a shared deadline, and the real data were binarised before the 80/20 split (audit A3). The test columns are therefore descriptive only.

**Results** (`summary/X1.md`, `summary/x1_curves.png`).
- *Final error.* At B every method except greedy ends at the same training error, within a few hundredths of a point. On planted data that is the planted error: 5.0 % independent, 5.0 % correlated.
- *Paired over the 38 configurations.* rand_ls ties grad_full on 34, is better on 3 and worse on 1. Against grad_mb: 32 ties, 4 better, 2 worse.
- *Time to the planted error.* rand_ls is far faster:

  | data | task | rand_ls | grad_full |
  | --- | --- | --- | --- |
  | independent, 10⁵ rows | CL | 0.6 s | 47 s |
  | independent, 10⁶ rows | CL | 2.0 s | 553 s |
  | independent, 10⁶ rows | RL | 23 s | 772 s |
  | correlated, 10⁶ rows | CL | 273 s | 990 s |
  | correlated, 10⁶ rows | RL | 182 s | 1,249 s |

  On correlated data at 10⁶ rows, the planted error is reached in 80–90 % of seeds by both methods.
- *Real data, test error.* grad_full and rand_ls agree within 0.17 points everywhere (largest gap: higgs RL k = 10, in favour of rand_ls).
- *Subsampling and greedy.* The subsample is worse than rand_ls on 22 of 36 configurations (Wilcoxon p = 7e-5), by up to 1.2 points (poker). Greedy is worse on all 38, by 10 points on average.
- *Anytime curves.* Local search reaches the final level of the gradient pipeline 1–3 orders of magnitude earlier on every panel.

**Finding.** Local search wins or ties. Scale does not argue for the gradient: the ½-rounded gradient model needs the same local search to finish, and gets there later. By the memorandum's decision rule, the scale story moves from the gradient to the local search. One choice differs from E9: X1 rounds the gradient at ½ and then descends, because T1 rounding at 10⁶ rows with k·m up to 1,790 parameters costs more than the budget.

### X2 — starts × move sets on the 65 circuits

**Question.** Does the start matter once stronger moves are used? Do older moves (Rückert & Kramer 2003) do as well?

**Setup** (`relax/x2_moves.py`).
- *Circuits.* The 65 circuits of E13 (k = 5, PDT depth 2), full data, 10 seeds, 150 s per run. The start's own CPU time counts against the 150 s.
  - *Audit:* this was not enforced for the gradient start. Its fit and rounding ran to completion before local search got max(0, 150 − start time). On 273 of the 9,360 runs (10 α circuits: audi, aust, krkp, mush and spli, CL-α and RL-α), the start alone took more than 150 s (up to 2,222 s), and the final error came after the deadline.
- *Starts.*
  - random;
  - prototype: items of a random positive row;
  - gradient: exact relaxation, 1,000 epochs, T1 rounding;
  - wthresh: weighted threshold, rounded at ½.
- *Move sets.*
  - flips;
  - swaps: flips + item swaps;
  - full: swaps + permutations;
  - rk: Rückert–Kramer stochastic local search with noise 0.25, generalised to RL and PDT, on itemset circuits only.

  Every move set except rk runs as descent followed by ILS.

**Results** (`summary/X2.md`).
- *Starts.* Against the random start, on the per-circuit median:
  - prototype and weighted-threshold starts tie under every move set: 3–7 wins and 3–7 losses out of 65, sign tests p ≥ 0.34.
  - The gradient start (*corrected after the audit*): at a strict 150 s, on the 55 circuits where all 10 gradient runs produced a start within the budget, it ties random. That is 1 win, 52 ties and 2 losses with full moves, 3 / 50 / 2 with swaps and 5 / 47 / 3 with flips.
  - On the remaining 10 α circuits (audi, aust, krkp, mush and spli; CL-α and RL-α), the gradient start alone takes a median of 150–2,160 s. It cannot start within the budget, and even with that extra time it ends worse than random on all 10. Examples: krkp RL-α 350 against 8.5, mush CL-α 15 against 0, spli RL-α 189 against 55.
  - The earlier "12 losses, 1 win (p = 0.003)" mixed these two groups.

  There the gradient α models start good (median start error 28 on CL-α, against 203 for random), but local search does not leave them: summed median gap 383 against 17 on CL-α, 684 against 107 on RL-α, including the overrun.
- *Moves.* For the random, prototype and weighted-threshold starts, swaps beat flips on 16–19 circuits and lose on at most 1 (p ≤ 1.5e-4); for the gradient start, 11 wins and 2 losses. *Correction (follow-up memo):* almost all of these wins are on α circuits. With the random start, swaps beat flips on 13 of the 26 α circuits (13 ties, p = 2e-4) and on only 3 of the 39 itemset circuits (36 ties, p = 0.25). Permutations add little over swaps (random start: 17 against 16 wins). On α circuits the summed gap on CL-α falls from 99 to 17.
- *Rückert–Kramer.* Over the 39 itemset circuits (random start, median over seeds), full moves beat RK on 23, tie on 16 and never lose (sign test p = 2e-7). *Corrections:*
  - The p = 4e-28 first quoted here counted each circuit four times, once per start.
  - Plain flips beat RK on exactly the same 23 circuits, so swaps do not explain the win; best-improvement descent with restarts does.
  - By circuit type the margin is CL (k-term DNF, RK's own problem) 4 wins and 9 ties (p = 0.12), RL 12 and 1 (p = 5e-4), and PDT 7 and 6 (p = 0.016). Most of the advantage is on rule lists and trees, where we extended their moves ourselves. The largest deficits are there: ttt RL 92 against 165–179, krkp RL 28 against 72–74.
  - RK ran with a single noise setting (0.25) and no restarts. F2 repeats the DNF comparison with tuned noise and equal restarts.
- *Anytime.* With full moves, 58–60 % of random or prototype runs are at the best known error after 1 s, and 78 % after 150 s.
- *Best known errors.* X2 improves the best known error on 13 circuits, among them spli RL 114 → 105, krkp CL-α 45 → 23 and spli RL-α 71 → 38. It misses on 1: soyb CL-α, 6 against Gurobi's proved 5.

**Finding.** The starts tie, so the start does not carry the method. *Corrected:* the search procedure does: best-improvement descent with restarts. Swaps matter for α-gates only. Against Rückert–Kramer the clear wins are on rule lists and trees; on k-term DNF, F2 shows two regimes: descent is as good or better on noisy real data (4 wins, 9 ties), and the walk is far better on consistent planted DNFs. The claim should therefore be generality and exact move evaluation, not the swap move. A trained α-gate model is a poor place to start local search; a random start is better.

### X3 — the MIP comparison from a fair start

**Question.** E2/E3 started the MIPs cold. Does "MIP stalls" still hold when HiGHS and Gurobi are warm-started from a good heuristic, and on the E9 sizes with model building counted (memo 1)?

**Setup** (`relax/x3_mip.py`, Gurobi through the 2-session queue; `summary/X3.md`).
- *Part A: the 65 circuits.*
  - Columns: the constant model, omegaps greedy (the warm start), HiGHS from greedy (1 h, 4 threads) and Gurobi from greedy (20 min, 16 threads).
  - Reference: the best local-search error of E13 / X2.
- *Part B: the E9 data* (m = 50, planted 5-term DNF, 5 % noise, N = 10³ to 10⁶, CL and RL, seeds 0–2).
  - Solvers: HiGHS from greedy (N ≤ 10⁵), Gurobi cold and Gurobi from greedy.
  - Limits: 600 s, 1 thread, model building included, a hard stop of 2 h, 96 GB.
  - Reference: X1's random start + local search at its budget, on the same generator and seeds.

**Results.**
- *Part A.* Both MIPs improve on the greedy start almost everywhere, but they reach the local-search optimum only on the easy circuits.

  | solver | improves greedy | reaches LS best | worse than LS | better than LS | proved optimal |
  | --- | --- | --- | --- | --- | --- |
  | HiGHS from greedy, 1 h | 51 / 65 | 25 | 40 | 0 | 18 |
  | Gurobi from greedy, 20 min × 16 threads | 52 / 65 | 35 | 30 | 1 | 22 |

  - The one circuit where Gurobi beats the E13/X2 best is soyb CL-α. Gurobi proves 5 there, which F1's gate-restart local search also reaches.
  - The largest gaps are on the large and α circuits: spli RL-α 574 against 38, spli RL 470 against 105, spli PDT 424 against 157, ttt RL-α 136 against 13, and krkp CL 127 against 71.
  - Gurobi's final bound is ≥ 1 on only 16 of 65 circuits.
- *Part B* (median % errors over 3 seeds; the planted error is about 5 %).

  | N | greedy | HiGHS from greedy | Gurobi cold | Gurobi from greedy | local search at B |
  | --- | --- | --- | --- | --- | --- |
  | 10³ CL / RL | 28.2 / 28.2 | **5.8** / 28.2 | 28.2 / 31.5 | 26.0 / 28.2 | **5.7** / **5.7** (60 s) |
  | 10⁴ CL / RL | 36.1 / 36.1 | **5.3** / 36.1 | 37.1 / 47.1 | 36.1 / 36.1 | **5.1** / **5.1** (120 s) |
  | 3·10⁴ | 36.4 | 36.4 (2,000 s wall) | 48.2 | 36.4 | — |
  | 10⁵ | 36.4 | no return in 6 h (5 of 6) | 47.8 | 36.4 | **5.0** (600 s) |
  | 3·10⁵ | 36.6 | — | 47.8 | 36.6 | — |
  | 10⁶ | 36.7 | — | out of memory | out of memory | **5.0** (1,800 s) |

  - With a warm start, HiGHS finds near-planted CL models up to 10⁴ rows, but it stays at the greedy start on RL and beyond 3·10⁴ rows.
  - Gurobi from greedy never moves from the warm start beyond 10³ rows, and Gurobi cold ends below greedy quality (31–48 %).
  - Every Gurobi bound on the E9 data is 0. Raw negative or infinite values are Gurobi's root bound before any LP solve, and are clipped to 0.
  - At 10⁶ rows, all 12 Gurobi runs were killed for memory (96 GB) during presolve, after 65–79 min. HiGHS at 10⁵ rows did not honour its 600 s limit: 5 runs were killed at 6 h, and the one that returned took 21,242 s.

**Finding.** "MIP stalls" holds from a fair start.
- *Small and easy circuits.* A greedy warm start makes HiGHS and Gurobi competitive: Gurobi reaches the local-search optimum on 35 of 65 circuits and proves 22.
- *Large or α circuits.* There they stay far above the local-search optimum.
- *Large data.* Beyond 10⁴ rows they do not improve the warm start at all, and at 10⁶ rows Gurobi cannot even presolve the model in 96 GB, while local search reaches the planted error.
- *Bounds.* MIP bounds remain trivial; X9's pattern LP is the only non-trivial bound we have.

### X4 — does better optimisation generalise? (E5 rerun with local-search models)

**Question.** The models found by local search fit the training data better. Do they also test better, once k and λ are chosen by inner CV? And does one α-gate do as well as the checklist MIP at the same size limit?

**Setup** (`relax/x4_cv.py`).
- *Folds.* The 13 CP4IM sets, on the omegaps 10-fold splits of E5, so every E5 baseline is paired fold by fold.
- *Families.* CL, RL, PDT, CL-α and RL-α, each fitted by local search (all moves, random start, best of 3 seeds).
- *Settings.*
  - fixed: k = 5 (PDT depth 2), λ = 0.
  - cv: (k or depth, λ) chosen by stratified 5-fold inner CV on the training fold, then refitted.
- *gate10.* One α-gate with at most 10 items, set against E5's checklist MIP, which also has at most 10 items.
- *Measures.* Test accuracy; literals as defined in E5.

**Results** (`summary/X4.md`).

| method | test acc. | literals | avg. rank |
| --- | --- | --- | --- |
| ls-rl-cv | 90.6 | 14.1 | 10.65 |
| ls-cl-cv | 90.5 | 15.3 | 11.12 |
| ls-cl-α-cv | 90.5 | 15.9 | 10.69 |
| ls-rl-α-cv | 90.4 | 17.1 | **9.42** |
| ls-pdt-cv | 89.2 | 10.6 | 11.65 |
| RIPPER | 90.5 | 16.3 | 12.15 |
| DiBRL, 32 + 32 units (E5c) | **91.1** | 2,199 | 9.50 |
| BRS | 90.0 | 12.0 | 12.15 |
| CART depth 5 | 89.7 | 77.5 | 12.27 |
| gradient CL-α (E5) | 89.3 | – | 13.27 |
| gradient RL (E5) | 89.1 | – | 12.73 |
| omegaps MIP CL (E5) | 79.0 | – | 20.50 |

- *Ranking.* Friedman over 13 datasets and 28 methods: χ² = 57.3, p = 6e-4, critical difference 12.0 ranks. ls-rl-α-cv has the best average rank (9.42), just ahead of DiBRL (9.50). All methods are within one critical difference of the best.
- *Pairwise.* Against RIPPER, ls-rl-cv is practically equivalent: +0.09 points, Bayesian P(ROPE) = 0.94. Against E5's gradient models it is better by 1.3–2.1 points, but not significantly (P_better 0.37–0.71). Against the omegaps MIPs it gains 11.6–12.9 points (P_better ≥ 0.99; Holm p 0.06–0.46). No comparison survives Holm at 0.05 except ls-cl-cv against the greedy rule list (p_holm = 0.047).
- *Inner CV against fixed.* Inner CV gains 0.5–1.6 points with every family and gives smaller models: RL 20.1 → 14.1 literals, CL-α 47.8 → 15.9, RL-α 57.3 → 17.1. No gain is significant on 13 datasets; for RL the gain is within the ROPE (P_rope 0.94).
- *α-gate against the checklist.* At the same 10-item limit, the CV α-gate reaches 87.7 % with 5.6 literals; the checklist MIP reaches 87.0 % with 8.2.
  - *Audit A6:* the checklist has only 125 of 130 folds (CBC returned nothing on 5 spli folds). On the 125 matched folds the gate reaches 87.6 % against 87.0 %, so the direction holds.
  - The checklist was run with its own solver and time limit; equal tuning budgets are not established. That is 7 wins, 2 ties and 4 losses, P_rope = 0.82, P_worse = 0.001.

**Finding.** Better optimisation does generalise, but only up to the level of the best rule learners. With k and λ chosen by inner CV, local-search rule models match RIPPER, BRS and CART-5 with fewer literals than CART and about the same as RIPPER. They beat the omegaps MIPs by 12 points. They do not beat the best baseline; with 13 datasets no difference among the top methods is significant. The α-gate is as accurate as the checklist at the same size and uses about a third fewer literals.

*Corrections (follow-up memo).*
- **Tuning explains much of the gain over the gradient.** At fixed k = 5, local search adds only 0.3–1.4 points over the E5 gradient models (CL 89.2 against 88.5, RL 89.4 against 89.1, CL-α 89.6 against 89.3). Inner CV adds a further 0.5–1.6. The E5 gradient models had no inner CV, so the 1.3–2.1-point comparison above is not like for like.
- **α-gates add no accuracy once k is tuned.** CL is at 90.45 % with or without gates; RL is at 90.6 % without and 90.4 % with. Their case is representation and size, not accuracy on these 13 datasets.

### X5 — representation or search? (E4 with local search)

**Question.** E4 concluded that threshold concepts need the α-gate: a DNF of up to 20 terms cannot match them. But E4 fitted both models with the gradient. Does the gap survive when both are fitted by local search?

**Setup** (`relax/x5_mofn.py`).
- *Data.* The E4 data: the same generator and the same draws. 90 configurations (n ∈ {6, 10, 14}, every m, noise 0 / 5 / 10 %) × 5 seeds.
- *Models.* One α-gate (k = 1) and DNFs with k ∈ {1, 2, 5, 10, 20}, each the best of 3 local-search restarts × 20 s.
- *Equal-time rerun.* The α-gate again with 15 restarts × 10 s (150 s, E4's median time), in `results/x5eq`.
- *Cube search.* For the noise-free disagreement δ, local search for the best 20-term DNF on the full cube (best of 5 × 300 s), against E4T's search and its lower bound.

**Results** (`summary/X5.md`).
- *The representation gap stays.* On balanced concepts (¼ < m/n ≤ ¾), the α-gate fitted by local search beats the best learned DNF by 1.0 point at n = 6, 7.0 at n = 10 and 6.3 at n = 14. E4's gradient gaps were 3.2, 10.0 and 10.7 points. On the full cube, local search for the best 20-term DNF finds the same δ as E4T on 14 of 30 (n, m), a lower δ on 9 (by at most 0.008; n = 14, m = 2–9, and n = 10, m = 2) and a higher δ on 7 (extreme m). The gap to the lower bound stays: at n = 14, m = 7, the best DNF found has δ = 0.164 against a bound of 0.026. So E4T's "no 20-term DNF is close" is not a search artefact.
- *Learning DNFs.* Local search learns better DNFs than E4's gradient where an exact one exists. At n = 6 the mean test error falls from 2.8 % to 0.25 %.
- *Recovering the planted α-gate.* Here the gradient does better.

  | n | local search | E4 gradient |
  | --- | --- | --- |
  | 6 | 0.87–0.90 | 0.57–0.63 |
  | 10 | 0.36–0.40 | 0.52–0.58 |
  | 14 | 0.11–0.19 | 0.46–0.49 |

  The equal-time rerun (15 × 10 s) recovers exactly the same planted gates as 3 × 20 s, cell by cell (overall 0.369 against E4's 0.527), so time is not the issue. On balanced n = 14 concepts, the local-search α-gate is off the target by δ = 1.4–10 % (noise-free), where the gradient α-gate is exact on 5 of 7 m.

**Finding.** The representation finding of E4 holds under local search: threshold concepts need the α-gate. Local search is better for DNFs.

*Correction (follow-up memo).* The gradient's advantage in recovering planted gates came from a flaw in the restarts, not from the landscape. With one gate, each ILS restart threw the whole gate away and drew 1 to 4 items, so a wide gate was never revisited. The memo's patch makes half of the restarts keep the gate and toggle 2–5 items, or draw a wide random gate. On the balanced cases (n = 10 and 14, noise 0 and 10 %, 5 seeds, 3 starts × 3 s), it recovers 140 of 140 planted gates, against 60 for X5's local search and 121 for E4's gradient. The patch is now merged as `--gate-kick` (commit ee00cd9), and F1 reruns the α arm at full budget.

### X6 — statistical power: 37 datasets for E14 and the E6d trees

**Question.** On 13 datasets, the gains from α-gates (E14) and from learned m-of-n tests in optimal trees (E6d) were not significant at the dataset level. Are they on 30 or more datasets?

**Setup** (`relax/x6_data.py`, `hpc/x6_stage1.sbatch`, `hpc/x6_e14.sbatch`).
- *Datasets.* 24 OpenML datasets binarised like CP4IM (`data/x6`):
  - credit-g, pima, heart-statlog, ionosphere, sonar, breast-w, wdbc, spambase;
  - monks 1–3, car, banknote, blood, ilpd, phoneme, kc1, pc1;
  - qsar, spect, haberman, churn, balance, climate.

  With the 13 CP4IM sets that makes 37.
- *E14 arm.* α-gates against itemsets, CL and RL, k fixed as in E14, 5 seeds × 10 folds:
  - hard: itemset terms;
  - soft: α-gates trained from scratch;
  - soft_from_hard: the itemset model turned into α-gates, then polished.
- *E6d arm.* Optimal depth-3 trees (DL8.5) on 10 folds with five test pools:
  - items;
  - grad: items + gradient itemsets;
  - ig3-topG: top-gain mined itemsets;
  - mofn: items + learned m-of-n gates;
  - grad-mofn: items + gradient itemsets + learned m-of-n gates.
- *Tests.* Over datasets: Wilcoxon signed-rank, and the Bayesian signed-rank test with a ROPE of ±1 point.

**Results** (`summary/X6.md`).
- *Rerun after the audit (A3).* The 24 OpenML sets had been binarised on the whole table before the CV split. The 18 with numeric features were rerun with the encoder fit on each training fold only (`omegaps_relax/encode.py`), for both the E14 and the E6d arms. The 6 purely nominal ones (monks1–3, car, balance, spect) get the same items on every fold and keep their runs, as do the 13 CP4IM sets. Pre-audit values are in brackets where they changed.

| comparison | datasets | Δ acc. (mean) | Δ acc. (median) | W / T / L | p | P(better) | literals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CL α-gates from itemsets vs itemsets | 37 | +1.44 (+1.48) | +0.85 (+0.96) | 24 / 6 / 7 | < 0.001 | 0.79 | 20.6 vs 15.8 |
| CL α-gates from scratch vs itemsets | 37 | +1.91 (+1.92) | +1.52 | 22 / 2 / 13 | 0.009 | 0.99 | 60.0 vs 15.8 |
| RL α-gates from itemsets vs itemsets | 37 | +1.63 (+1.59) | +0.65 (+0.53) | 27 / 3 / 7 | < 0.001 | 0.71 | 16.2 vs 11.5 |
| RL α-gates from scratch vs itemsets | 37 | +1.69 (+1.83) | +1.48 | 23 / 1 / 13 | 0.035 | 0.99 | 38.8 vs 11.5 |
| tree: items + gradient itemsets + m-of-n vs items | 37 | +3.19 (+3.47) | +1.47 (+1.69) | 25 / 3 / 9 | 0.002 | 0.98 | 71.1 vs 6.2 |
| tree: items + m-of-n vs items | 37 | +3.00 (+3.23) | +1.59 | 24 / 2 / 11 | 0.005 | 0.96 | 75.7 vs 6.2 |
| tree: items + gradient itemsets vs items | 37 | +1.05 (+1.12) | +0.22 | 21 / 3 / 13 | **0.056** (0.042) | 0.42 | 20.2 vs 6.2 |

- *New datasets alone.* The 24 new datasets confirm the gate results: CL +1.60 (p < 0.001), RL +1.70 (p < 0.001), m-of-n trees +3.6 to +3.7 (p ≤ 0.007).
- *Related datasets (audit A11).* monks1–3 share one feature domain. Counting them as one unit (35 units):
  - CL gates from itemsets: +1.33 (p < 0.001).
  - RL gates from itemsets: +1.56 (p < 0.001).
  - m-of-n trees: +2.59 (p = 0.004).
  - Gradient-itemset trees: +0.89 (p = 0.08).

  Without monks at all (34 units), the gate and m-of-n results stay significant (p ≤ 0.013).
- *Duplicate rows (audit A11).* Many held-out rows have the same binned feature vector and label as a training row (for example banknote and phoneme). This is a sampling property of these datasets, not a leak, but the tests do not measure generalisation to new feature combinations.
- *Medians and size (memo 3).* The median gains are about half the means: 0.85 point for CL, 0.65 for RL and 1.5 for m-of-n trees. A few threshold-like datasets lift the means. Every gain has a size cost:
  - m-of-n trees use 71–76 literals against 6.2;
  - CL gates from scratch use 60 against 16;
  - only gates grown from itemsets stay close in size (CL 20.6 against 15.8; RL 16.2 against 11.5).
- *Where the gains are.* The largest gains are on threshold-like concepts, all nominal or CP4IM data and so unaffected by the rerun:
  - CL: monks2 +7.8, balance +5.5, spli +5.0;
  - RL: spli +12.3, balance +6.9, monks2 +5.4, car +5.2;
  - m-of-n trees: monks2 +26, balance +20, ttt +17.5, monks1 +15.
- *Where α-gates lose.* pima (−0.8 CL), blood (−0.4 CL), ilpd and spect (−0.4 / −0.5 RL), and a few CP4IM sets by up to 0.5 point.

**Finding.** With 37 datasets, α-gates and m-of-n tests give significant dataset-level gains at a fixed number of patterns or depth. This survives the audit rerun with training-only binning and counting monks as one unit. The gains are +1.4 to 1.9 points for α-gate rules (medians 0.65–1.5) and +3.0 to 3.2 for depth-3 trees (medians about 1.5), always with more literals. Trees over gradient itemsets alone are no longer significantly better than item trees (p = 0.056). F7 tests the gates at equal size with tuned k. Two caveats remain.
1. E14 fixes k. X4 and F7 find no gain from gates once k and λ are tuned, except for concept learning on threshold-like data.
2. The m-of-n trees use about 12 times more literals than item trees (71–76 against 6), because each test is a gate over many items. Under a shared literal limit they tie (F7).

The claim that can be made is "gates are significantly more accurate at a fixed number of patterns or a fixed depth", not "at equal size".

### X7 — MDL rule lists (Prop. 4 lifting) against greedy and branch and bound

**Question.** Is the lifted relaxation of Prop. 4 useful for a non-decomposable score, here the MDL code length of a probabilistic rule list? How does it compare with the greedy and branch-and-bound searches of Aoga et al. (DS 2018)?

**Setup** (`relax/x7_mdl.py`, `relax/omegaps_relax/mdl.py`).
- *Score.* The criterion follows the DS 2018 slides; the paper itself could not be fetched. Data bits are Σ n_r H(n_r⁺ / n_r) with fitted heads. Model bits per active rule are log m + log(N+1) + |r| log m.
- *Data.* K = 5 slots, the 13 CP4IM sets plus car, full data.
- *Methods.*
  - greedy-t: PRL greedy over mined itemsets with 1–3 items and support ≥ t.
  - bb-t: best-first branch and bound over the same itemsets, 600 s, greedy incumbent.
  - ls: local search on the refitted score from a random list, 60 s, 10 seeds.
  - lifted: gradient on the lifted F(θ, q), then T1 at fixed q, refit q, polish, ILS; 60 s in total, 10 seeds.
  - greedy+ls: local search from the greedy list.
  - lsc-t and greedy+lsc-t (*added after the audit, A9*): local search whose rules must all be mined candidates of greedy-t / bb-t (`mdl.CandLocalSearch`). One version starts from a random list (10 seeds), the other from the greedy list. Each gets 60 s, mining time included.
    - Why: ls searches every conjunction, while greedy and B&B only see the mined itemsets, so the earlier comparison mixed search and language.
- *The score* is a reconstruction of the DS 2018 criterion, not the original code.

**Results** (`summary/X7.md`).
- *Local search against the DS 2018 searches.*
  - ls, lifted and greedy+ls reach the best list found on 12 of 14 datasets in median, with 6.4 excess bits on average.
  - Greedy and B&B reach it on 5–7 datasets, with 110–129 excess bits.
  - The largest gains are mush (856 → 168 bits), krkp (920 → 451), ttt (651 → 520 in median, 450 for the best seed), spli (915 → 844) and soyb (274 → 235).
  - B&B proves optimality only on zoo within 600 s; on the other sets it is cut off.
- *Same candidates (audit A9): search or language?* Restricted to exactly the itemsets greedy and B&B use, local search (median over 10 seeds, 60 s) still beats B&B's 600 s list.

  | t | lsc vs greedy | lsc vs B&B | mean gain over B&B | full language vs lsc | mean extra gain |
  | --- | --- | --- | --- | --- | --- |
  | 0.05 | 7 better / 7 equal / 0 worse | 6 / 8 / 0 | −75 bits | 4 / 9 / 1 | −29 bits |
  | 0.10 | 8 / 6 / 0 | 6 / 8 / 0 | −63 bits | 7 / 7 / 0 | −46 bits |

  - mush shows both parts: 856 bits for greedy and B&B, 324 for local search over the same 5 % candidates, 168 over all conjunctions. krkp: 920 → 758 → 451.
  - On ttt the restricted search is better than the unrestricted one (450 against 520 bits): the smaller space is easier to search in 60 s.
  - On zoo, the one set where B&B proves optimality over its candidates, local search matches it.
- *The lifted chain.* T1 rounding never exceeds F(θ), and refitting q never exceeds T1, on all 14 datasets and all seeds (the chain of Prop. 4). But the gradient alone stays near the empty list on the hard sets (after polish: mush 1,085 bits, krkp 864) and ILS does the rest. After 60 s the lifted start ties the random start on all 14 datasets.

**Finding.** Prop. 4 works as stated: the lifted relaxation is exact and T1 rounding never loses. On MDL rule lists, though, the gradient adds nothing over a random start. Local search on the refitted score beats the DS 2018 greedy and B&B searches by a wide margin within one minute.
- *After the audit,* the comparison over identical candidates shows that most of that margin is search: about 60–75 of the 110–129 excess bits.
- The rest comes from the wider language (longer and rarer conjunctions): another 30–45 bits.
- B&B's "optimal" lists are optimal only over the candidates, and only proved on zoo.

### X8 — CNF, scoring systems and learned thresholds

**Question.** The paper claims the framework covers more than DNF rules. Do CNF rules, scoring systems and learned thresholds work end to end, with numbers?

**Setup** (`relax/x8_breadth.py`, `relax/omegaps_relax/breadth.py`).
- *Protocol.* 10-fold CV. Local search is the best of 3 seeds × 10 s. The gradient runs use the exact relaxation and T1 rounding, then 10 s of local search.
- *CNF (k = 5 clauses).* A CNF on (X, y) is exactly a DNF (CL) on (1 − X, 1 − y). On the 13 CP4IM sets.
- *Scoring systems.* Integer weights 0–3 on at most 10 items, with a threshold; the exact relaxation uses a score-distribution DP. Compared with a 0/1 α-gate, logistic regression rounded to the same weights, and full logistic regression. On the 13 CP4IM sets.
- *Learned thresholds.* k = 5 patterns where each (pattern, feature) picks none, ≥ c or < c over training-decile cuts. Compared with fixed quintile items and CART of depth 3 and 5. On 14 numeric OpenML sets from X6.

**Results** (`summary/X8.md`; Bayesian signed-rank over datasets, ROPE 1 point).

| row | ours | test acc. | literals | against | Δ | P(better) / P(rope) |
| --- | --- | --- | --- | --- | --- | --- |
| CNF | cnf-ls | 89.0 | 24.2 | dnf-ls 89.2 | −0.2 | 0.20 / 0.24 |
| | cnf-grad | 89.6 | 29.3 | | | |
| scoring | score-ls | 88.3 | 9.1 | α-gate 87.1 | +1.1 | 0.58 / 0.42 |
| | | | | LR rounded 83.4 | +4.9 | 0.98 / 0.01 |
| | | | | LR, all items 92.2 | −3.9 | 0.00 / 0.00 |
| | score-grad | 88.9 | 9.5 | | | |
| thresholds | thr-ls | 85.4 | 23.8 | quintile items 83.8 | +1.6 | 0.86 / 0.12 |
| | | | | CART-3 84.5 | +0.8 | 0.78 / 0.06 |
| | | | | CART-5 84.8 | +0.6 | 0.41 / 0.57 |
| | thr-grad | 85.8 | 25.1 | | | |

- *Checks.* T1 rounding ended at or below F(θ) in all 400 gradient runs. The CNF relaxation equals the CL relaxation on the complemented data to 4.6e-13.
- *CNF rules.* As accurate as DNF rules, with no significant difference.
- *Scoring systems.* Better than one 0/1 gate by 1.1 points (10 wins of 13). Much better than rounding logistic regression to the same weights (+4.9, P_better 0.98). Unconstrained logistic regression on all items stays 3.9 points ahead, with 39 items against 9.
- *Learned thresholds.* Beat fixed quintile items by 1.6 points (10 wins of 14, P_better 0.86). Equal to or better than CART-3 and CART-5 in accuracy.
- *Gradient against local search.* In all three rows the gradient variant (relaxation + T1 + 10 s local search) is 0.4–0.6 points better than local search alone, within the ROPE (P_rope 0.92–0.96).

**Finding.** The breadth claim is backed by three rows of Table 2 that run end to end. Each new model class works with its exact relaxation and T1 rounding, and each is at least as accurate as its natural baseline.

### X9 — a column-generation lower bound for k-term DNF under 0-1 loss

> **Status (2026-12-28): rerun complete; every bound below comes from the fixed driver, which passes the brute-force check.**
> - *Second pricing bug.* It was reported with a 12-row counterexample: positives 000×3 and 110×3; negatives 100, 010×3 and 101×2; K = 3. The optimum is 3 (A ∧ B), but the disaggregated driver certified 4.
>   - Cause: the branch and bound skipped adding an item whenever the coverage of the rows with non-zero duals did not change. In the disaggregated master, a column that differs only on zero-dual negatives brings different rows ζ_i ≥ w_k. It is a different column and can improve the LP.
>   - The aggregated LP is unaffected, because a column's aggregated reduced cost depends only on the duals.
> - *Fix* (commit cdeb5b7). The closure test now uses the full cover, and so does the identity of the columns already in the master.
> - *Brute-force check* (`relax/x9_verify.py`). It solves the full LP over all columns and finds the integer optimum by enumeration, on 603 random tiny instances (up to 8 items, plus forced time-outs).
>   - Old driver: disaggregated bounds above the integer optimum on 15 instances, and above the full LP on 46.
>   - Fixed driver: 0 violations of either kind, and every converged LP equals the full LP.
> - *Why the earlier check missed it.* It compared bounds with local-search solutions, so it catches only bounds above a *known* solution, not bounds between the optimum and that solution.
> - *Effect of the rerun* (39 disaggregated runs; the buggy ones are kept in `results/x9_disagg_closurebug`).
>   - Most converged bounds are unchanged.
>   - soyb rises (K = 3, 5, 10: 20 → 23, 9 → 12, 2 → 3), because the old driver also missed improving columns in the RMP.
>   - mush K = 3 drops by one (38 → 37).
>   - Bounds of runs that do not converge drop (aust K = 3: 16 → 2, hecl K = 5: 1 → 0, krkp K = 3: 5 → 0), because each pricing round now explores more nodes.

**Question.** The compact MIP's LP relaxation is empty (bound 0 for every K ≥ 2, Prop. 2), and Gurobi's global bounds after 20 minutes are 0 on most CP4IM sets. Does an LP over whole patterns (Dash et al. 2018, adapted to 0-1 loss) give a non-trivial lower bound?

**Setup** (`relax/x9_colgen.py`).
- *Variables and constraints.* One variable w_k ∈ [0, 1] per distinct training cover (conjunctions with the same cover share one column); rows are merged into duplicates.
  - *Audit A1:* this cover quotient preserves the integer problem, since two conjunctions with one cover are interchangeable. So its LP is a valid relaxation.
  - For disagg it can be stronger than an LP with one column per conjunction: weight split over duplicate columns would weaken ζ_i ≥ w_k.
  - `relax/x9_verify.py` checks against this quotient LP and the exact integer optimum, and now exits non-zero on any violation.
  - Positives must be covered: ξ_i + Σ_{k∋i} w_k ≥ 1.
  - Negatives pay ζ_i ≥ (1/K) Σ_{k∋i} w_k (agg). The disagg variant adds ζ_i ≥ w_k for every generated column.
  - Σ_k w_k ≤ K.
- *Why not Dash et al.'s charge.* Their Hamming charge counts a negative once per covering term, so it overcounts the 0-1 error and is not a lower bound on it.
- *Column generation.* Columns are priced exactly by branch and bound.
- *Reported bound.* The Farley / Lagrangian bound Σμ − K · max(0, max gain) during the run, or the LP value at convergence, rounded up to an integer.
- *Instances.* 13 CP4IM sets × K ∈ {3, 5, 10}; 4 h per run, 15 min per pricing round.

*A bug found and fixed.* The first disagg run reported bounds above known solutions on 7 of 39 problems (e.g. mush K = 5: 120 against a known 0). The pricing search pruned against the best gain of any column, including columns already in the master. In the disaggregated master those can price positive under the aggregated duals, so improving unseen columns were cut and convergence was declared too early. After that fix (commit 74dddca) the comparison with local-search solutions showed 0 violations, but it could not detect the second bug (see the status note above). The runs with the first bug are kept in `results/x9_disagg_buggy`.

**Results** (`summary/X9.md`; best of the agg and disagg bounds against the best model known).

| dataset | K = 3 | K = 5 | K = 10 | Gurobi global bound, K = 5 |
| --- | --- | --- | --- | --- |
| spli | 484 / 574 | 219 / 492 | 88 / 358 | 1 |
| ttt | 85 / 220 | 33 / 92 | 0 / 0 | 0 |
| prtu | 34 / 42 | 21 / 34 | 7 / 23 | 23.8 |
| mush | 37 / 104 | 0 / 0 | 0 / 0 | 0 |
| soyb | 23 / 26 | 12 / 16 | 3 / 7 | 2 |
| vote | **11 / 11** | 5 / 7 | 1 / 2 | 0 |
| hecl | 18 / 37 (agg) | 4 / 22 (agg) | 0 / 4 | 0 |
| lymp | 7 / 14 | 2 / 6 | 0 / 0 | 0 |
| hepa | 4 / 9 | 1 / 2 | 0 / 0 | 0 |
| aust | 21 / 59 (agg) | 0 / 44 | 0 / 24 | 0 |
| krkp | 0 / 137 | 0 / 71 | 0 / 2 | 0 |

- *Non-zero bounds.* At K = 5, the bound is non-zero on 8 of 13 datasets and above Gurobi's best global bound on 7. On prtu, Gurobi's bound (23.8) is better. At K = 3 the bound proves vote optimal (11), and reaches 81–88 % of the best known error on spli, prtu and soyb (44 % on hepa).
- *Gaps.* At K = 5 the bounds reach 36–75 % of the best known error on ttt, spli, prtu, soyb and vote. At K = 10 they mostly vanish.
- *Convergence.* Column generation converges within seconds to minutes on 9 of 13 datasets. On audi, aust, hecl and krkp (many items, many near-optimal columns) it does not converge in 4 h, and the Lagrangian bound stays near 0.
- *agg against disagg.* The disaggregated LP is stronger where both converge (ttt K = 5: 33 against 19; spli K = 3: 484 against 391; soyb K = 5: 12 against 9), but 5–60 times slower. It converges on the same 9 datasets.

**Finding.** A pattern LP gives the first non-trivial lower bounds for k-term DNF under 0-1 loss on these data: at K = 3 and K = 5, on 8 of 13 sets at K = 5, above Gurobi's global bounds on 7 of them, and proving vote optimal at K = 3. It does not close the gap, it weakens quickly as K grows, and it stalls on the larger item sets. It is enough to back "why MIP bounds fail here" with a constructive alternative, but not to certify local-search solutions in general.

## Follow-up experiments F1–F14 (second and third memos, then F8–F14)

The second memo (`ijcaidefi-fu.zip`, 27 Dec 2026) corrected five conclusions (applied above in X2, X4 and X5) and asked for four follow-ups. Their tables are in `summary/F1.md` … `summary/F4.md`.

### F1 — gate-kick restarts

**Question.** X5 showed the gradient recovering wide planted α-gates more often than local search. The memo traced this to the restarts. Does fixing them remove the gradient's last advantage, at full budget?

**Setup.** `omegaps-ls --gate-kick` (commit ee00cd9), from the memo's patch. On α-gate circuits, half of the ILS kicks keep the gate and toggle 2–5 items (2 times in 3), or draw a wide random gate with a random α; the item cap is respected. Two reruns:
- the α arm of X5: 90 configurations × 5 seeds, 3 × 20 s, `results/f1/x5`;
- the 26 α circuits of X2: 4 starts × 3 move sets × 10 seeds × 150 s, 3,120 runs, `results/f1/x2`.

**Results** (`summary/F1.md`).

| planted gates recovered | n = 6 | n = 10 | n = 14 | all |
| --- | --- | --- | --- | --- |
| F1 local search, gate kicks (3 × 20 s) | 90 / 90 | 118 / 150 | 141 / 210 | **349 / 450** |
| E4 gradient (15 restarts, ~150 s) | 54 / 90 | 84 / 150 | 99 / 210 | 237 / 450 |
| X5 local search (3 × 20 s) | 80 / 90 | 56 / 150 | 30 / 210 | 166 / 450 |

- *Balanced concepts* (¼ < m/n ≤ ¾): F1 recovers all 225, against 208 for the gradient and 124 for X5. Its mean test error on balanced concepts sits at the label-noise level: 0.0, 5.0 and 9.4 % at noise 0, 5 and 10 %, against 0.4, 5.5 and 9.9 % for the gradient and 3.0, 8.4 and 12.2 % for X5.
- *Paired with X5:* lower test error on 190 of 450 runs, higher on 71 (p = 1e-13). No gate is recovered by X5 alone.
- *X2 α circuits, median over seeds against X2:* gate kicks win on 8–13 of the 26 circuits in every (start, move set) cell and lose on at most 2 (sign tests p ≤ 0.04).
- *New best errors.*

  | circuit | X2 best | F1 best |
  | --- | --- | --- |
  | spli CL-α | 96 | 56 |
  | spli RL-α | 38 | 23 |
  | aust CL-α | 14 | 6 |
  | aust RL-α | 11 | 5 |
  | soyb CL-α | 6 | 5 (Gurobi's proved optimum, the one circuit X2 missed) |

- *Starts.* The gradient start is still worse than a random start on α circuits: 11 losses and no win with full moves (p = 0.001). Prototype and weighted-threshold starts tie.

**Finding.** The gradient's one remaining win came from the restart flaw. With gate kicks, local search recovers more planted gates than the gradient at a fraction of the time, and improves the best known error on 5 of the 26 real α circuits. The claim "the gradient is needed for final quality" is contradicted everywhere we can test it.

### F2 — a fair comparison with Rückert–Kramer on k-term DNF

**Question.** X2 ran Rückert & Kramer's (2003) stochastic local search with one noise setting and no restarts, and it lost. Does our search still win on their own problem, k-term DNF, once their method is tuned and both get the same restarts?

**Setup** (`relax/f2_rk.py`).
- *Tuning.* RK's three noise settings (pg1, pg2, ps; separate flags `--pg1/--pg2/--ps`) are tuned per problem on {0.05, 0.1, 0.25, 0.5}³ (64 settings). Tuning uses short runs on seeds and instances not used later.
- *Restarts.* Every method is the best of 5 independent restarts from random models, with equal time per restart.
- *Methods.* ours-full (descent + ILS, all moves), ours-flips, rk-tuned, rk-0.25 (X2's setting).
- *Problems.*
  - Real: the 13 CP4IM sets, k = 5, 10 seeds, 5 × 30 s.
  - Planted, noise-free: k-term DNFs with terms of l items over m items, density set so about half the rows are positive. (k, m, l) ∈ {(3, 32, 4), (5, 64, 6), (10, 64, 8), (10, 100, 10)}; N from 100 to 3,200; 10 instances per cell; 5 × 12 s, stopped at 0 errors.

  Planted DNFs with 2–3-item terms on uniform items were solved by every method in milliseconds and were dropped.

**Results** (`summary/F2.md`).
- *Real data (noisy).* Median training errors over 10 seeds:
  - ours-full ties tuned RK on 9 datasets and beats it on 4 (aust 44 against 53, hecl 22 against 23.5, hepa 2 against 3, prtu 34 against 36). It never loses. Per (dataset, seed): 36 better, 94 equal, 0 worse (p = 3e-11).
  - Tuning helps RK only a little (3 wins over the 0.25 setting, 10 ties).
  - Flips alone do as well as the full move set.
- *Planted DNFs (consistent).* RK is far better.

  | | instances solved | time to a consistent DNF |
  | --- | --- | --- |
  | rk-tuned | 230 / 240 | 0.001–0.05 s on most cells |
  | rk-0.25 | 210 / 240 | |
  | ours-full | 147 / 240 | 0.5–14 s where it succeeds |
  | ours-flips | 143 / 240 | |

  With 10 terms of 8–10 items and N ≥ 400, ours solves none and ends 20–680 errors away; rk-tuned solves 100 % except at N = 400, the hardest size (80 % and 20 %). On the easy families (k ≤ 5), all methods solve everything, RK 100–1,000 times faster.

**Finding.** On noise-free k-term DNF, RK's target-driven moves are clearly better than our best-improvement search: they repair one misclassified example at a time, which is what a consistent solution needs. On real data our search matches or beats tuned RK. *Audit:* "no consistent DNF exists" is wrong for audi, mush and zoo, which have zero-error models in these runs. Seeds of one dataset are not independent, so the dataset-level counts (4 wins, 9 ties, 0 losses) are the evidence, not the per-seed p-value. RK also starts with every CL switch on and ours with fair-coin switches, so the comparison is between the algorithms as implemented.

The paper may claim:
- one search for many circuits (rule lists, trees, gates, MDL lists), where RK's moves were never defined and our generalisation of them loses (X2);
- on DNF, two regimes rather than parity: best-improvement descent with restarts is as good or better on noisy real data, and RK's walk is far better on consistent planted DNFs.

It may not claim to beat RK on DNF learning as such. The next step, a hybrid that runs both, is F5.

### F3 — getting out of the remaining traps

**Question.** Some seeds still stop on a poor plateau: poker RL k = 5 at 47.56 % (X1), ttt RL-α at 89 errors against 13 (X2). Do wider kicks, stagnation restarts or subsample-then-polish rounds get out?

**Setup** (`relax/f3_traps.py`). Two new options: `--kick-size r` (perturb r patterns per kick) and `--restart-after s` (a fresh random model after s seconds without a new best). Variants, at the original budgets:
- base;
- kick2;
- restart (after B/10; 10 s on X2);
- kick2+rs;
- subpolish: rounds of [ILS on 20,000 random rows for B/30, then full-data ILS for B/15]. X1 only.

Problems:
- six X1 configurations whose seeds disagreed (poker, covtype, higgs and census rule lists), 10 seeds;
- the 9 X2 α circuits whose median missed the best, 10 seeds, with gate kicks.

**Results** (`summary/F3.md`).
- *X1, per (configuration, seed) against base:* subpolish is better on 35, equal on 12 and worse on 13 (p = 0.002, −0.50 points on average). kick2+rs is 32 / 13 / 15 (p = 0.019), restart 28 / 18 / 14 (p = 0.044), and kick2 alone 25 / 20 / 15 (p = 0.15).
  - poker RL k = 5: base leaves every seed at 45.65–47.56 %; kick2 brings 9 of 10 seeds to 45.52 %.
  - poker RL k = 10: the median falls from 45.25 % to 43.37 % with subpolish.
  - Test errors follow (poker k = 5: 47.1 → 45.6 %).
- *X2 α circuits:* there is no universal winner.
  - ttt RL-α is solved by diversification: 13 errors on 10 of 10 seeds with kick2+rs and 9 of 10 with restart, against 4 of 10 for base.
  - The same variants hurt on spli and aust: kick2+rs is worse than base on 41 (circuit, seed) pairs and better on 16 (p = 0.001).

**Finding.** On large data, the plateaus of X1 are escaped by more diversification, best by subsample-then-polish rounds, which also give the best test error. On the small α circuits, diversification helps only where the landscape has a deep trap (ttt); elsewhere the default intensification is better. A portfolio is the practical answer: alternate kick sizes, or run seeds with different settings.

### F4 — X8 at equal time

**Question.** In X8, each gradient variant (exact relaxation, T1 rounding, then local search) led the local-search-only method by 0.4–0.6 points. It also had the fit time on top of the same local-search budget. Is the lead only extra time?

**Setup** (`relax/x8_breadth.py --equal-time`; 400 (dataset, fold) jobs, the X8 folds).
- *Equal time.* The gradient variant is fitted first and takes T_fit seconds. Then T = max(30 s, T_fit + 10 s). The gradient variant polishes by local search until T. Every local-search method gets T in total, as 3 restarts of T/3.
- *Gate restarts.* The scoring-system and gate local searches are also run with F1-style gate kicks (*-kick).
- *Time.* Median T: CNF 30 s, scoring systems 86 s, thresholds 30 s.
- *Reruns.* 17 jobs ran out of memory at 6 GB (mush, spli); they were rerun at 16 GB, and 8 of them again with 8 h.

**Results** (`summary/F4.md`; test accuracy, mean over datasets; Wilcoxon with Holm correction and a Bayesian signed-rank test with a 1-point ROPE).

| part | gradient variant | local search at equal time | difference | P(within ±1 point) |
| --- | --- | --- | --- | --- |
| CNF rules, k = 5 (13 sets) | cnf-grad 89.63 % (29.4 literals) | cnf-ls 89.08 % (24.0) | +0.55, 7 / 1 / 5, p = 0.48 | 0.95 |
| scoring systems (13 sets) | score-grad 89.07 % (9.4) | score-ls 88.38 % (9.2); **score-ls-kick 89.23 % (9.2)** | +0.69 against plain; −0.16 against kick, 5 / 0 / 8, p = 0.89 | 0.67; 0.87 |
| learned thresholds (14 sets) | thr-grad 85.55 % (24.4) | thr-ls 85.38 % (23.4) | +0.17, 7 / 0 / 7, p = 0.47 | 0.99 |

- With gate kicks, local search for scoring systems overtakes the gradient variant (89.23 against 89.07 %). For the 0/1 α-gate, kicks change little (87.37 against 87.14 %, ROPE 0.99).
- The X8 conclusions about the representations hold at equal time:
  - learned thresholds against quintile items: +2.04, 11 / 0 / 3, p_Holm = 0.027 (+1.95, 0.049 before the audit). The 140 threshold jobs were rerun with the quintile items fit on each training fold only (audit A3); before, the items arm used bins fit on all rows, while the thresholds were already training-only;
  - scoring systems against the 0/1 gate: about +2 points;
  - scoring systems against rounded LR: about +5.9 points.
- *Checks:* T1 ended at or below F(θ) in all 400 gradient runs. The CNF/CL duality holds to 4.6e-13.

**Finding.** The gradient variants' X8 lead was extra time. At equal time, every difference between the gradient variant and local search lies within the 1-point ROPE (probability 0.67–0.99), and none is significant. Local search with gate kicks is at least as good on scoring systems. X8's breadth claim holds, with local search alone: CNF, scoring systems and learned thresholds all run end to end and keep their accuracy.

### F5 — one search for both regimes: hybrids of descent and Rückert–Kramer's walk

**Question.** F2 found two regimes:
- best-improvement descent with restarts wins on noisy real data;
- RK's example-driven walk wins on consistent planted DNFs.

Is there a hybrid that is never clearly worse than the better of the two parents (memo 3)?

**Methods** (`src/solvers/local_search.rs`; `relax/f5_hybrid.py`, `relax/f5_x1.py`).
- *Parents.* ours-full is descent + ILS with all moves. rk-tuned is the RK walk with F2's tuned noise; rk-0.25 is X2's untuned walk.
- *The portfolio* (the memo's patch, merged as `--hybrid`). Alternating time slices of a persistent RK walk and the ILS; the slices double every 4 rounds. The best model of each walk slice is descended and handed to the ILS if it is not worse, and a fresh walk starts every 4 rounds.
  - P-rot rotates 4 fixed noise settings, so it needs no tuning.
  - P-tuned uses the tuned noise.
- *Two simpler hybrids of my own:*
  - H1: ILS kicks are, adaptively, either bursts of 500 RK steps or the usual re-draw;
  - H2: the RK walk with an exact descent every 2000 steps.

**Protocols.**
- F2: best of 5 random restarts at equal time per restart. Real data: 13 CP4IM × {CL, RL, PDT} × 10 seeds, 5 × 30 s. The 240 planted F2 instances: 5 × 12 s, stopped at 0 errors.
- X2: the 39 itemset circuits, one 150 s run with X2's seeds.
- X1: the 38 large configurations (10³–10⁶ rows) × 10 seeds at the X1 budgets (60–1,800 s), one run from a random start. The descent parent is X1's rand_ls run. No tuned noise exists for these data, so only P-rot and the untuned walk (rk-0.25) were run.

**Results** (`summary/F5.md`; sign tests; "better parent" = the better of ours-full and rk-tuned on each row).

| part | P-rot vs better parent | P-tuned vs better parent | H1 vs better parent | H2 vs better parent |
| --- | --- | --- | --- | --- |
| real, F2 protocol, 39 circuits (medians) | 0 / 39 / 0 | 0 / 39 / 0 | 1 / 37 / 1 | 0 / 16 / 23 |
| real, per (circuit, seed), 390 | 6 / 378 / 6 | 4 / 379 / 7 | 5 / 369 / 16 (p = 0.03) | 0 / 179 / 211 |
| X2 budget, 39 circuits (medians) | 0 / 38 / 1 | 1 / 38 / 0 | 1 / 37 / 1 | — |
| X2 budget, per (circuit, seed), 390 | 10 / 363 / 17 (p = 0.25) | 10 / 372 / 8 | 12 / 360 / 18 | — |
| planted, per instance, 240 | 7 / 228 / 5 | 4 / 233 / 3 | 0 / 190 / 50 | 3 / 229 / 8 |
| planted solved (of 240) | 227 | 228 | 189 | 227 |
| X1, 38 configurations (medians), vs descent | 3 / 30 / 5 (p = 0.73) | — | — | — |
| X1, per (configuration, seed), 380 | 33 / 308 / 39 (p = 0.56) | — | — | — |

The parents for reference: ours-full solves 145 of the 240 planted instances and rk-tuned 229. On real data ours-full beats rk-tuned on 24 of 39 circuits and never loses.

- *The portfolio has no weak regime.*
  - On real circuits it reaches the best median on 38 of 39. The exceptions are one or two errors on aust RL and spli RL.
  - On the hard planted families (10 terms of 8–10 items) it solves what the walk solves, in similar time: for example 100 % at N = 800–3,200 within 0.02–0.7 s, where the descent alone solves nothing.
  - At N = 400, the hardest size, it does better than the walk on k10 m64 l8 (median 3 errors against 5) and worse on k10 m100 l10 (60 % solved against 80 %).
- *At scale (X1) the portfolio ties the descent.*
  - Its 5 configuration-level losses are at most 0.1 % relative (for example higgs RL k = 10: 263,195 against 262,983).
  - Its largest difference is a win on the F3 trap: poker RL 373,282 against 389,965 at k = 5 and 357,265 against 371,087 at k = 10.
  - Real-data test errors differ by −0.10 points on average (range −2.09 to +0.71).
  - It reaches its best model as fast: median 15 s against 17 s.
  - The untuned walk alone is worse on 34 of 38 configurations.
- *Rotating noise is as good as tuned noise.* P-rot against P-tuned shows no systematic difference, so the hybrid needs no tuning.
- *Both simpler hybrids fail the test.*
  - H1 keeps the descent's real-data quality but solves only 189 of the 240 planted instances: short RK bursts are swamped by the descent.
  - H2 solves the planted instances but loses on 23 of 39 real circuits: a walk with occasional descent does not have the ILS's intensification.

**Finding.** The memo's portfolio meets the criterion on all four parts. It is never clearly worse than the better parent: it ties the descent on noisy real data at both budgets and on X1's configurations up to 10⁶ rows, where it also escapes the poker trap, and it ties the tuned walk on consistent planted DNFs, with no noise tuning. It can therefore lead the paper as one local search for both regimes. H1 and H2 show that the combination must give each component its own time slices; interleaving the moves is not enough.

### F6 — the gradient where it has its best chance: hard planted DNFs up to 10⁶ rows

**Question.** In the memo's pilot, the gradient with 2k terms pruned to k beat the descent alone 11 to 0 on hard planted DNFs, and all its wins were at the largest N. With more rows and at equal CPU time, does the relaxation beat the hybrid search (memo 3)?

**Setup** (`relax/f6_hard.py`, 120 instances).
- *Data.* Planted DNFs with k = 10 terms of 8 items (m = 64) or 10 items (m = 100), positive rate about ½. N = 3,200, 10⁴, 3.2·10⁴, 10⁵, 3.2·10⁵ or 10⁶; label noise 0 or 5 %; 5 instances per cell.
- *Methods.*
  - grad-k: the repo gradient (X1 protocol: full-batch Adam, 1000 epochs, early stop) with k terms, rounded, then ILS.
  - grad-2k: the same with 2k terms, pruned greedily to k (E9b), then ILS.
  - hybrid: the F5 portfolio from a random start, with rotating noise.
  - descent: ILS alone from a random start.
- *Equal CPU time.* Both gradient fits run first. T = max(X1 budget, slower fit + 10 % of the budget); every method has T in total, and the gradient's fit counts against it. In practice T is 120–1,800 s, since the fits take 7–1,060 s.

**Results** (`summary/F6.md`).

| method | reaches the planted error (of 120) | median excess error | per instance against the hybrid |
| --- | --- | --- | --- |
| hybrid | **120** | 0 | — |
| grad-2k | 111 | 0 | 0 wins / 111 ties / 9 losses (p = 0.004) |
| grad-k | 15 | 2.5–6.7 % of rows | 0 / 15 / 105 |
| descent | 0 | 9.9–23 % of rows | 0 / 0 / 120 |

- *The relaxation's best case is real.* With 2k terms, the rounded and pruned gradient model is already at the planted error on 86 % of instances, before any local search. It recovers all 10 planted terms (structurally: the patterns, whether or not switched on; audit B3) in the median, at every N up to 10⁶, with or without noise. Here the gradient clearly beats the descent alone: 120 of 120 instances better.
- *The hybrid still ties or wins everywhere.* It reaches the planted error on every instance, with all 10 terms recovered, and it is never worse than grad-2k.
- *Time.* The hybrid is much faster. Its median time to the planted model at 10⁶ rows is 54–389 s, against 775–1,070 s for grad-2k, which is mostly its fit time. At N ≤ 10⁵ it takes 0.04–14 s, against 10–115 s.
- *Bad local optima.* grad-k ends 2.5–6.7 % of rows above the planted error, and the descent alone 10–23 %. Ten long terms make the descent's landscape full of bad local optima, which the walk escapes.

**Finding.** Contribution 3 holds without exception. On the hard planted DNFs where the relaxation has its best chance, the overparameterised gradient (2k → k) is the strongest gradient variant and beats the descent alone. But the hybrid local search reaches the planted model on all 120 instances, ties or beats the gradient on every one, and gets there several times sooner. The relaxation helps only against the descent alone; once the search has the example-driven walk, it is not needed.

### F7 — are gates better at equal size, with tuned k?

**Question.** X6 found significant gains from α-gates (+1.5 points) and m-of-n tree tests (+3.2) on 37 datasets, but at a fixed k or depth, and with more literals. With k and λ tuned for itemsets and gates alike, and trees under one shared limit on literals, does any accuracy gain remain (memo 3)?

**Setup** (`relax/f7_size.py`; the 37 X6 datasets: 13 CP4IM + 24 OpenML; the omegaps 10-fold CV).
- *Rule circuits* (1,480 jobs).
  - CL, RL, CL-α and RL-α share one grid: k ∈ {1, 2, 3, 5, 8, 10}, λ ∈ {0, 0.5, 1, 2} (cost per selected item, in training errors).
  - (k, λ) is chosen by 5-fold inner CV and refit on the outer training part, as in X4. The local search uses F1's gate restarts for gates.
  - The fixed k = 5, λ = 0 setting is kept for reference.
- *Trees* (370 jobs). DL8.5 over three test families, each of which includes every single item:
  - items;
  - sets: + MMRFS itemsets;
  - mofn: + the m-of-n gates of local-search gate circuits.
- *The shared literal limit.* A candidate (depth d, test-size cap s) has at most (2^d − 1)·s literals, and is allowed under a limit L when that bound is ≤ L, for L ∈ {7, 15, 31}. The candidate is chosen by 5-fold inner CV, and the composite tests are rebuilt on every inner training part. So every tree respects the limit by construction, and nothing leaks from the test folds.

**Results** (`summary/F7.md`; over datasets, Wilcoxon with Holm, Bayesian signed-rank with ROPE ±1 point).
- *Rerun after the audit (A3).* The 18 X6 datasets with numeric features are now binarised on each training part only, inner CV parts included. The 13 CP4IM sets and the 6 purely nominal X6 sets (monks1–3, car, balance, spect) get the same items either way and keep their runs. The pre-audit values are given in brackets where they changed.

| comparison | mean Δ | median Δ | W / T / L | p | P(ROPE) / P(better) | literals |
| --- | --- | --- | --- | --- | --- | --- |
| CL gates vs CL itemsets, both tuned | +2.23 (+2.30) | +0.09 (+0.28) | 20 / 8 / 9 | 0.012 | 0.50 / 0.50 | 35.5 vs 15.2 |
| … without monks2 and balance (35) | +1.13 (+1.20) | — | 18 / 8 / 9 | 0.033 | 0.72 / 0.28 | |
| … CP4IM only (13, unchanged) | +0.97 | — | 5 / 4 / 4 | 0.45 | 0.88 / 0.12 | |
| RL gates vs RL itemsets, both tuned | +1.37 (+1.17) | +0.17 (0) | 22 / 3 / 12 | 0.074 (0.28) | 0.89 / 0.11 | 28.6 vs 13.3 |
| … without monks2 and balance (35) | +0.40 | — | 20 / 3 / 12 | 0.18 | 0.98 / 0.02 | |
| tree, mofn vs items, L = 7 | +0.25 | 0 | 2 / 32 / 3 | 0.71 | 1.00 / 0.00 | 4.4 vs 4.4 |
| tree, mofn vs items, L = 15 | +0.34 (+0.28) | 0 | 6 / 27 / 4 | 0.58 | 1.00 / 0.00 | 7.3 vs 7.3 |
| tree, mofn vs items, L = 31 | +1.16 (+0.94) | 0 | 13 / 18 / 6 | 0.15 (0.67) | 1.00 / 0.00 | 10.7 vs 10.2 |
| tree, mofn vs sets, L = 31 | +0.74 (+0.57) | 0 | 13 / 12 / 12 | 0.71 | 0.99 / 0.00 | 10.7 vs 11.0 |

- *Tuning matters more than gates.* Inner CV adds 1.0–1.7 points to every family (for example CL itemsets 84.8 → 85.8 %, p = 0.008). For gates it also cuts the size from 112 literals to 29–36: local search from scratch with λ = 0 grows wide gates.
- *CL gates keep a gain, at twice the size.*
  - The gain is concentrated in threshold-like concepts: monks2 +28, balance +15, sonar +8.6, car +6.9, spli +6.2.
  - It is small elsewhere: the median is +0.09, and the largest losses are ilpd −4.1, ionosphere −1.2 and breast-w −0.9.
  - On the 13 CP4IM sets it is not significant (+0.97, p = 0.45), which confirms X4.
- *RL gates bring nothing significant once tuned:* +1.37, p = 0.074, P(ROPE) 0.89. Without monks2 and balance: +0.40, P(ROPE) 0.98.
- *At equal size, m-of-n tests do not help trees.* Under every limit, mofn ties items and sets (medians 0, P(ROPE) ≥ 0.99, p ≥ 0.15). Inner CV picks an m-of-n test in only 6 % (L = 7), 8 % (L = 15) and 15 % (L = 31) of the trees. X6's +3.2 points for m-of-n trees came from their 71–76 literals.
- *Size as deployed (audit A7).* The rerun jobs also record every active pattern of the returned model, including rules that decide no training row.
  - On 478 tuned models, this deployed size differs from the counted size in 0.8 % (CL gates) to 1.7 % (RL gates) of the models.
  - Means: 39.1 against 38.6 literals for CL gates, 31.6 against 31.4 for RL gates; no change for itemsets.

**Finding.** Gates may not claim a general accuracy gain. This is unchanged by the audit rerun.
- *At equal size, none:* trees with m-of-n tests tie item trees under shared literal limits.
- *With tuned k, a small one:* for rule lists none significant; for concept learning a significant mean gain (+2.2, p = 0.012) but a median of +0.1. That gain comes from threshold-like concepts and costs over twice the literals.

The defensible claim is about representation. A single gate expresses threshold concepts that DNFs need many terms for (E4T, X5), and this is where the accuracy gains are (monks2, balance, car). Gates are not more accurate on typical tabular data. The monks2 and balance gains are on nominal data, so the audit's binning issue cannot have produced them.

### F8 — search in the space of m-of-n gates

**Question.** Two ways to use gates inside the search (`f8_gates.patch`, `relax/f8_gates.py`, `src/solvers/local_search/gates.rs`):
- (a) *Gate walk.* Does Rückert–Kramer's example-driven walk, extended to α-gates and run in the F5 portfolio (`--gate-walk --hybrid`), help on gate circuits as the walk helps on DNFs?
  - A misclassified row is drawn, and one gate that can correct it moves one unit of margin towards it.
  - The unit moves are: add a present item; drop an absent item and lower α; or change α.
  - If no single gate can correct the row, a gate on the row's decision path is moved. This one change was made to the patch, to match `rk_step`; the patch moved any gate.
- (b) *Gate space.* Does searching an itemset circuit over gates, then tightening each gate to an AND by the cheapest change, help on DNFs (`--gate-space`, with or without the walk)?

**Setup.** Every method of a job starts from the same seeds and gets the same time.
- *gates:* ten planted a-of-n gates over 64 items, 5-of-8, 8-of-10 and 9-of-10, N ∈ {800, 1,600, 3,200, 10⁴}, label noise 0 or 5 %, 10 instances. Best of 5 restarts × 12 s, stopped at 0 errors on clean data. Baseline: F1's gate restarts.
- *alpha:* the 26 α circuits of X2, 10 seeds, 150 s.
- *planted:* the 240 F2 DNF instances, 5 × 12 s.
- *real:* 13 CP4IM × CL / RL / PDT itemset circuits, k = 5, 10 seeds, 150 s. Baseline: the F5 portfolio.

**Results** (`summary/F8.md`).
- *Gate walk, planted gates.*
  - It reaches the planted error on 107 of 240 instances, against 118 for gate restarts. Per instance it is better on 34, equal on 99 and worse on 107 (sign test p = 5·10⁻¹⁰).
  - It helps only on clean 9-of-10 gates (3,200 and 10⁴ rows: 20 against 16).
  - It loses on 5-of-8 with 1,600 rows (5 against 16) and on noisy 9-of-10 with 3,200 rows (0 against 6).
  - The pilot's gains on 3,200-row instances (`pilot_f8.csv`) do not hold over all sizes.
- *Gate walk, α circuits.* 3 better (aust CL, aust RL, spli CL 61 against 68), 21 equal, 2 worse (spli RL 47.5 against 39, ttt RL 92 against 53), in medians over seeds.
- *Gate space, planted DNFs.*
  - Instances solved: gate space 166 of 240, gate space with the walk 192, the portfolio 229.
  - It is never better per instance: 0 / 166 / 74 and 0 / 192 / 48.
  - The losses are the 10-term families from 200 rows up. Tightening a gate solution costs the errors the walk avoids.
- *Gate space, real circuits.* Tied: 1 better, 37 equal and 1 worse on 39 circuits, for both variants.

**Finding.** Neither use of gates inside the search helps.
- RK's walk does not carry over to α-gates. The unit-margin moves are too weak against gate restarts, which re-draw a whole gate.
- Searching DNFs through gates and tightening them loses to searching DNFs directly.
- F1's gate restarts stay the search for gates, and F5's portfolio the search for itemsets.

### F9 — BoolXAI (Rosenberg et al. 2023) as a baseline

**Question.** The closest prior work: local search over Boolean formulas with m-of-n gates, with public code ([BoolXAI](https://github.com/fidelity/boolxai), Rosenberg et al., MAKE 2023).
- *What BoolXAI does.* It learns one formula over items and negated items with And, Or, AtLeast, AtMost and Choose operators, by simulated annealing over local moves, under caps on complexity (operators + literals) and depth.
- *How we differ.*
  - Several tasks in one circuit language: rule lists, trees and others, not only one classifier.
  - Exact move evaluation, descent with restarts and the RK portfolio, against Metropolis acceptance of random moves.
  - The exact relaxation, and solver certificates.
- *What F9 measures.* How BoolXAI compares on the one task it covers, concept learning: held-out accuracy, and training error at equal time.

**Setup** (`relax/f9_boolxai.py`, boolxai 1.0.0).
- *Our changes to BoolXAI.* The search is BoolXAI's own. We change only the following:
  - the metric is accuracy (our objective), computed with NumPy;
  - every fit gets a wall-clock budget, split into 4 annealing runs whose schedule length comes from the measured iteration rate. A pilot found no clear winner among 1, 4 and 16 runs. At the 3 s inner budget, 4 runs give schedules of about 500 iterations, BoolXAI's default;
  - every run sees all training rows (`max_samples=None`), and it runs on one core, as ours do.
- *Compatibility fixes.* Its pins (numpy 1.24, scikit-learn 1.2) predate Python 3.12, so it is installed without them. Its `predict` fails under scikit-learn 1.6, so `best_rule_` is evaluated directly.
- *cv* (370 jobs). The F7 protocol: the same 37 datasets, outer and inner folds, training-only binning and budgets (inner fits 3 s, refit best of 3 × 10 s).
  - BoolXAI is tuned over max_complexity ∈ {5, 8, 12, 20, 30, 50} × regularization ∈ {10⁻⁴ (default), 10⁻³, 10⁻²}, with depth ≤ 3 and all operators: 18 settings, against F7's 24.
  - It is compared with F7's tuned circuits on the same folds.
- *opt* (299 runs). Training error on the 13 CP4IM sets, 10 seeds, 150 s (the X2 budget), no complexity cap, no penalty. Two languages:
  - native: all operators, depth 3;
  - gates: Or, And, AtLeast, depth 2. This contains every CL gate circuit, and allows any number of gates and negated items.
  - It is paired with F8's runs on the same sets and seeds: CL-α with k = 5 (gate restarts and gate walk), and the CL itemset portfolio.
  - BoolXAI makes about 1,400 moves per second (4 runs of 53,000–59,000 iterations in 150 s), so native also gets 10× the time (1,500 s, 3 seeds) to separate its search from its speed.
- *lim* (370 jobs). BoolXAI under the F7 trees' shared literal limits L ∈ {7, 15, 31}, on the same folds.
  - BoolXAI caps complexity (operators + literals), not literals, so F9 adds a literal cap: a proposed move over the cap is drawn again, as BoolXAI treats its own complexity cap, and the random start is capped too.
  - Candidates: cap ℓ ∈ {3, 5, 7, 10, 15, 20, 31} × the 3 regularization values, each fitted once on the 5 inner splits. For each L, the candidate with ℓ ≤ L and the fewest inner errors is refit, as F7 chooses trees.
  - Every returned formula is checked to have at most L literals.

**Results** (`summary/F9.md`; tests over datasets as in F7).

| tuned, 37 datasets | test acc. % | literals (mean) | vs BoolXAI: Δ | W / T / L | p | P(better) |
| --- | --- | --- | --- | --- | --- | --- |
| BoolXAI | 85.37 | 4.6 | | | | |
| CL itemsets | 85.76 | 15.2 | +0.39 | 19 / 2 / 16 | 0.51 | 0.70 |
| RL itemsets | 86.90 | 13.3 | +1.53 | 16 / 2 / 19 | 0.37 | 0.89 |
| CL gates | 87.99 | 35.5 | +2.62 | 22 / 3 / 12 | 0.009 | 1.00 |
| RL gates | 88.27 | 28.6 | +2.90 | 20 / 2 / 15 | 0.024 | 1.00 |

- *Accuracy.*
  - Our gate circuits beat BoolXAI significantly, by 2.6–2.9 points. Itemset circuits tie it.
  - BoolXAI's models are 3–8 times smaller. Inner CV picks its smallest cap (complexity 5) in 145 of 370 folds, and 14 % of its formulas have at most one literal.
  - It wins on small noisy sets, where tiny formulas generalise: hecl +8.1 over CL itemsets, heart-statlog +4.8, spect +6.3, haberman +4.6.
  - It loses where a larger model is needed and its search does not find one: ttt 75.4 against 100, krkp 89.5 against 99.5, spli 82.0 against 94.1–96.4, mush 95.3 against 100, monks1 94.8 against 100.
- *Search, training errors after 150 s* (median over seeds):

| | aust | hecl | krkp | mush | prtu | spli | ttt | vote |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BoolXAI gates, 150 s | 69 | 49 | 245 | 120 | 50.5 | 467.5 | 236 | 12.5 |
| BoolXAI native, 150 s | 65.5 | 33 | 180 | 96 | 42.5 | 491 | 188 | 9 |
| BoolXAI native, 1,500 s | 64 | 29 | 180 | 4 | 41 | 330 | 172 | 9 |
| ours, CL itemsets k = 5 (portfolio) | 45 | 22 | 71 | 0 | 34 | 492 | 92 | 7 |
| ours, CL gates k = 5 (gate restarts) | 7.5 | 0 | 23 | 0 | 26 | 68 | 92 | 0 |

  - Our 5-gate circuits reach lower training error than every BoolXAI arm on 12 of 13 sets (zoo: all 0; sign test p = 0.0005). At 10× the time BoolXAI still loses on 11 of 13 (p = 0.001). Its native language is larger (depth 3, negations, any number of gates).
  - Even k = 5 itemset DNFs beat BoolXAI at 150 s on 11 of 13 sets (p = 0.006). At 1,500 s they win on 8, tie on 3 and lose on 2 (spli, lymp).
  - The median BoolXAI formula has 5–10 literals with no complexity cap. Annealing with random moves rarely grows a formula that pays.

- *At equal literal limits* (lim; Δ = trees − BoolXAI):

| L | BoolXAI | tree, items | tree, itemsets | tree, m-of-n | Δ m-of-n | W / T / L (BoolXAI) | p (Holm) | P(BoolXAI worse) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 85.18 % (3.9 lit.) | 84.41 (4.4) | 84.58 (4.4) | 84.66 (4.5) | −0.53 | 19 / 2 / 16 | 1.0 | 0.21 |
| 15 | 85.33 (4.6) | 85.38 (7.3) | 85.53 (7.2) | 85.72 (7.4) | +0.39 | 13 / 3 / 21 | 0.70 | 0.79 |
| 31 | 85.62 (5.0) | 86.12 (10.2) | 86.54 (11.0) | 87.28 (10.7) | +1.67 | 15 / 2 / 20 | 0.21 (p = 0.07) | 0.95 |

  - Under every limit BoolXAI ties all three tree families: no difference is significant, and none of its own is either. At L = 7 it is ahead of every tree family by 0.5–0.8 points, also not significant.
  - It does not use a larger limit. Its mean size grows only from 3.9 to 5.0 literals as L goes from 7 to 31, while the trees grow from 4.4 to 10–11. Inner CV picks the smallest cap (3) in 111 of 370 folds even at L = 31.
  - At L = 31 the m-of-n trees lead by 1.7 points, not significant after Holm. The lead comes from the datasets where F9 cv found BoolXAI's search falling short: monks2 +12.2, spli +11.5, ttt +9.9, balance +7.9, sonar +6.3, mush +5.8. BoolXAI's best datasets are small and noisy: hecl −6.1, spect −3.7, ionosphere −3.7, audi −3.2.

**Finding.** On the one task BoolXAI covers, our gate circuits are more accurate (+2.6 points over 37 datasets, p = 0.009). Our search fits the training data far better than BoolXAI's, even when BoolXAI gets ten times the time and a larger language.
- *The cost is size.* BoolXAI's tuned formulas are 3–8 times smaller, and our itemset circuits only tie it.
- *Under shared literal limits, a tie.* With 7, 15 or 31 literals, BoolXAI ties our DL8.5 trees over items, itemsets or m-of-n tests: no significant difference either way. At L = 31 the m-of-n trees lead by 1.7 points (p = 0.07, Holm 0.21). That lead comes from concepts BoolXAI's search does not find (monks2, spli, ttt, balance), not from more literals per se.
- *What the paper can claim.* A better search over the same kind of language, and the multi-task circuits. It cannot claim higher accuracy per literal: at equal limits BoolXAI's formulas, with fewer literals still, are as accurate as our trees.

### F10 — BoolXAI against our search under the same total-literal limit

**Question.** F9 compared training errors with no size limit, where our circuits used many more literals. Under the same total limit on literals, from 5 to 50, does our search still fit the data better than BoolXAI?

**Setup** (`relax/f10_literals.py`, `summary/F10.md`).
- *The limit in our search.* `omegaps-ls --max-total L` caps the items of all patterns together.
  - Each pattern may hold at most min(max-items, L − the other patterns' items). Every move that adds items respects this: add moves, the walk's specialising moves, gate kicks, random and prototype patterns, random models. Patterns may be empty under it.
  - The cap counts every pattern, including CL patterns switched off, so it is never looser than BoolXAI's (literals in its formula).
  - Without the cap, every random draw is unchanged: descents are identical to the previous binary on 8 configurations.
  - A test runs every search variant under caps 0–20: no model is over the cap, and every reported error is true. 174 tests pass.
- *BoolXAI.* F9's literal cap, native language (depth 3) and the Or/And/AtLeast language (depth 2), regularization 0.
- *Data and budget.* 13 CP4IM sets, CL, full data, L ∈ {5, 10, 15, 20, 30, 50}, 10 seeds, 150 s per method on one core.
  - Ours: k = 5, gates with gate restarts, itemsets with the F5 portfolio.

**Results** (training errors; per limit, median over seeds, then over the 13 sets: better / equal / worse for ours).

| L | gates vs BoolXAI native | itemsets vs BoolXAI native | median errors: gates / itemsets / BoolXAI native | median literals used: gates / itemsets / BoolXAI native |
| --- | --- | --- | --- | --- |
| 5 | 4 / 2 / 7 (p = 0.55) | 1 / 1 / 11 (p = 0.006) | 43 / 58 / 41 | 5 / 5 / 5 |
| 10 | 11 / 2 / 0 (p = 0.001) | 6 / 2 / 5 | 18 / 27 / 34.5 | 10 / 10 / 9 |
| 15 | 12 / 1 / 0 | 11 / 1 / 1 | 13 / 16 / 35 | 15 / 15 / 8 |
| 20 | 12 / 1 / 0 | 11 / 1 / 1 | 10 / 16 / 33.5 | 20 / 18 / 8.5 |
| 30 | 12 / 1 / 0 | 11 / 1 / 1 | 8 / 16 / 33 | 30 / 20 / 9 |
| 50 | 12 / 1 / 0 (p = 0.0005) | 12 / 1 / 0 | 2.5 / 16 / 34.5 | 50 / 21 / 9 |

- *At 5 literals BoolXAI holds its own.* Its native language ties our gates and beats our itemset DNF on 11 of 13 sets (hecl 40.5 against 43 and 53, lymp 12.5 against 16 and 19, mush 89 against 112 and 116). Negated literals and its extra operators buy more per literal.
- *From 10 literals up, our gates win everywhere.* Examples at L = 10: mush 0 against 94, spli 340 against 486.5, ttt 154 against 199.5.
  - Pooled over all runs, ours is better in 605 runs, equal in 98 and worse in 77 against native (Wilcoxon p = 1.7·10⁻⁹¹), and 657 / 103 / 20 against BoolXAI's gate language.
- *BoolXAI does not use a larger limit.* It stays at 5–9 literals even when 50 are allowed: its annealing does not grow formulas that pay.
- *k = 5 caps our itemsets.* They saturate at about 20 literals (16 median errors from L = 20 on). F12 lets the number of terms vary.

**Finding.** At equal size our search fits the data better than BoolXAI as soon as 10 or more literals are allowed. At 5 literals BoolXAI's richer per-literal language ties or wins. Together with F9 (equal accuracy under literal limits), the claim is about search, not about accuracy per literal.

### F11 — Local-MIP (CP 2024) on the 65 circuits, and Gurobi at our budget

**Question.** Is the MIP comparison (E2, X3) fair to MIP-based search?
- *A local-search MIP solver.* Does Local-MIP (Lin et al., CP 2024), run on the exact MIPs of X3, close the gap to our search?
- *The budgets.* What does Gurobi's larger budget (20 min × 16 threads against our 150 s × 1 core) buy?

**Setup** (`relax/f11_localmip.py`, `summary/F11.md`).
- *Local-MIP.* Version 2.0.10 (MIT licence; the CP 2024 paper used 1.0), built with GCC 13, statically linked.
- *The models.* `run_grb.py --write-mps` builds each X3 model through the Gurobi queue and writes it as `.mps`.
  - The greedy warm start is written too. Local-MIP does not complete a partial start: from the bare `.mst` its warm runs ended worse than the greedy start (audi RL 3 → 53). So Gurobi completes the start (its first incumbent, solution limit 1) and writes every variable. All 65 completed starts have exactly the greedy error.
- *Arms.* cold (Local-MIP's default start), 150 s, seeds 1–5; warm (from greedy), 150 s, seeds 1–5; warm, 1,200 s (Gurobi's X3 limit, one core), seed 1. One core each, 715 runs.
  - Every solution is mapped back to a model by variable name and its training errors recomputed: all 715 equal Local-MIP's objective.
- *Gurobi at our budget.* From the same greedy start, 150 s, one thread, through the queue (65 runs); every solution re-checked.
- *References.* Our search at the X2 budget, median over 10 seeds at 150 s on one core: F5's portfolio for itemset circuits, F1's gate restarts for α circuits. X3's Gurobi from greedy, 20 min × 16 threads.

**Results** (median training errors over seeds; 65 circuits).

| solver, budget | reaches our 150 s search | better than it | improves greedy |
| --- | --- | --- | --- |
| Local-MIP cold, 150 s × 1 | 12 | 0 | 35 (24 worse than greedy) |
| Local-MIP from greedy, 150 s × 1 | 16 | 0 | 42 |
| Local-MIP from greedy, 1,200 s × 1 | 20 | 0 | 50 |
| Gurobi from greedy, 150 s × 1 thread | 20 | 0 | — |
| Gurobi from greedy, 1,200 s × 16 threads (X3) | 35 | 1 (soyb CL-α, 5 = F1) | 52 |

- *Local-MIP and Gurobi tie at equal budget.* Local-MIP from greedy is better on 12 circuits, equal on 31 and worse on 22 (p = 0.12). With 20 min on one core, it is better on 25, equal on 25 and worse on 15 against Gurobi at 150 s.
- *Large and α circuits stay at or near the greedy start for both.* spli RL-α 574 for all four warm-started MIP runs against 47.5 for our search; krkp CL 180 (Gurobi 20 min × 16: 127) against 71; mush CL 120 against 0; ttt RL-α 226 (Local-MIP, 20 min) and 210 (Gurobi, 150 s) against 53; aust CL-α 61 and 64 against 10.5.
- *Cold Local-MIP* starts from all zeros and often stays at a trivial model on the large sets (spli 1,652–1,655, mush CL 4,208).
- *The budget matters for Gurobi.* At our budget it reaches our result on 20 circuits; with 20 min × 16 threads, on 35. It is worse than its own 20 min result on 38 of 65.

**Finding.** Neither a local-search MIP solver nor Gurobi at equal budget beats our search on any circuit. The larger Gurobi budget used in X3 lifts it from 20 to 35 circuits at our result. That is why we keep it: the comparison stays conservative, and the text states it (see "Budgets" in the common setup).

### F12 — Dash et al. (2018) column generation as a heuristic

**Question.** X9 used column generation for a lower bound. As a learner, how good are the DNFs of Boolean rules via column generation (BRCG; Dash, Günlük & Wei, NeurIPS 2018) against our search, under the same total-literal limits as F10?

**Setup** (`relax/f12_brcg.py`, `summary/F12.md`).
- *BRCG as in the paper.*
  - Master: the Hamming-loss LP min Σ_P ξ_i + Σ_Z Σ_k a_ik w_k, s.t. ξ_i + Σ_k a_ik w_k ≥ 1 (i ∈ P). The paper's hard complexity bound is written as Σ_k deg_k w_k ≤ L, F10's limit.
  - Pricing: AIX360's beam search, the authors' scalable pricing, vendored unchanged (Apache 2.0). The dual of the literal bound is the cost per literal.
  - Final step: the restricted master solved as an integer program over the generated columns (HiGHS via scipy.milp instead of CPLEX).
  - Scored by the 0-1 training errors of the learned DNF. 150 s on one core, deterministic.
  - Column generation converged in all 78 runs; 77 integer programs were solved to optimality and 1 hit the time limit.
- *Ours, choosing the number of terms as BRCG does.* The itemset search (F5 portfolio) under `--max-total L`, with the 150 s split over k ∈ {2, 3, 5, 8, 10} (k ≤ L, 30 s each); the best training error is kept. 10 seeds, 780 runs.
  - k = L, the literal match of BRCG's language, fails. From a random start, many short patterns cover every row, and no single move changes the error (the all-positive plateau). Under a full total cap the walk cannot specialise. The k = L runs (780) lose to BRCG in 73 of 78 cells and reach the trivial error at L = 50 on several sets (krkp 1,527, mush 3,916), as does plain descent at k = 50 without a cap. Without a cap, the portfolio escapes it (krkp 2 at k = 50).
  - A cost of 0.01 per item does not help for k ≥ 20: the search then empties every pattern. This is a limit of our CL search from random starts at large k, not of the cap.

**Results** (training errors; ours: median over 10 seeds).

| L | 5 | 10 | 15 | 20 | 30 | 50 |
| --- | --- | --- | --- | --- | --- | --- |
| ours (best k) vs BRCG: better / equal / worse | 5 / 8 / 0 | 5 / 7 / 1 | 5 / 8 / 0 | 8 / 4 / 1 | 7 / 5 / 1 | 5 / 6 / 2 |
| krkp: BRCG / ours | 181 / 181 | 168 / 159 | 150 / 84 | 147 / 71 | 136 / 31 | 160 / 3 |
| spli: BRCG / ours | 492 / 492 | 429 / 429 | 375 / 375 | 341 / 358 | 277 / 358 | 180 / 358 |
| aust: BRCG / ours | 73 / 71 | 69 / 60 | 63 / 53 | 59 / 47 | 54 / 36 | 43 / 24 |

- Over the 78 (dataset, limit) cells, ours is better in 35, equal in 38 and worse in 5 (sign test p = 1·10⁻⁶).
  - The losses: spli at L = 20, 30 and 50, where our 10 terms are too few (BRCG: median 36 literals at L = 50, in many short clauses), soyb at L = 10 (26 against 23), and vote at L = 50 (2 against 0).
  - BRCG can also get worse as L grows (krkp 136 at L = 30, 160 at L = 50): the Hamming-loss master is not the 0-1 loss.
- Our gate circuits (F10, k = 5): better in 50 cells, equal in 25, worse in 3. With k fixed at 5, our itemsets lose more often than they win (19 / 24 / 35): five terms are too few at large L (ttt: BRCG 0 at L = 30, ours 92).
- BoolXAI native (F10) against BRCG: better in 12 cells, equal in 11, worse in 55.

**Finding.** As a heuristic for small DNFs, column generation is a strong baseline: it beats BoolXAI and our k = 5 itemsets.
- *Our search with a free number of terms wins or ties in 73 of 78 cells.* It loses only where more than 10 terms are needed.
- *A weakness found on the way.* Our CL search from random starts fails at large k: 20 or more patterns under a total cap, or 50 patterns without the portfolio. A start that switches most patterns off would be the fix to try; F13 tries the empty model.

### F13 — our search from the empty model at k = L

**Question.** F12 found that our CL search fails at k = L from a random start. The author's pilot (`summary/f13_pilot.csv`: 6 sets × L ∈ {20, 50} × 2 seeds, 20 s) started from the empty model instead and beat the 150 s random start in all 12 cases (spli L = 50: 192 against 692). Does this hold on all 78 cells? How does it compare with BRCG, and how fast is it: what is our error after 2 s, about BRCG's time?

**Setup** (`relax/f13_empty.py`, `summary/F13.md`; the memo's specification was not available, so this follows the pilot).
- *The empty model.* A start file with every pattern switched off and empty, so every row is predicted negative. No code change: patterns are switched on and grown by the ordinary moves, within the cap.
- *F12's setting.* CL, k = L, `--max-total L`, 13 CP4IM sets × L ∈ {5, 10, 15, 20, 30, 50} × seeds 0–9, one core.
- *Two arms of 150 s each.* ILS (`--moves full`) and the F5 portfolio (`--hybrid`), 1,560 runs.
- *The time question.* The improvement trace of each run gives its error at any time: reported at 2 s, 20 s (the pilot) and 150 s, and at BRCG's own time in each cell (median 2.2 s).
- *Pilot check.* 35 of the 48 pilot rows are reproduced exactly at 20 s (spli L = 50 ILS: 192). The rest differ by timing alone: the search runs a fixed time, not a fixed number of moves.

**Results** (training errors; per cell, median over 10 seeds; better / equal / worse for F13 over the 78 (dataset, L) cells).

| F13 (ILS from empty) | against BRCG | against k = L from random, 150 s | against best k ≤ 10, 150 s (F12) | against gates, k = 5 (F10) |
| --- | --- | --- | --- | --- |
| at BRCG's time (median 2.2 s) | 27 / 33 / 18 (p = 0.23) | — | — | — |
| at 2 s | 27 / 33 / 18 | 73 / 4 / 1 | 11 / 33 / 34 | 1 / 22 / 55 |
| at 150 s | 27 / 34 / 17 (p = 0.17) | 73 / 4 / 1 (p = 8·10⁻²¹) | 11 / 34 / 33 (p = 0.001) | 1 / 23 / 54 |

- *The empty start removes the failure.* Against k = L from random it is better in 73 cells and worse in 1, for both arms (hybrid 69 / 7 / 2). Examples at L = 50: krkp 41 against 1,527, spli 192 against 692.
- *It converges within a second and then stalls.* The median time of the best model is 0.4 s at L = 50 (0.07 s at L = 20). Only 10 % of runs improve after 2 s, and 3 % after 20 s. So 2 s and 150 s give almost the same table.
  - The model fills the cap at once (literals = L in the median run) with many short patterns (19 at L = 50, about 2.6 items each). Under a full cap the kicks cannot specialise, as in F12.
- *The time question.* At BRCG's own time, our error ties BRCG's (27 / 33 / 18, p = 0.23).
  - Ours wins where many literals help: krkp 41 against 160 at L = 50 and 56 against 136 at L = 30, aust 29 against 43, hecl 5.5 against 7.
  - It loses on mush at small L (164 against 120 at L = 5, 40 against 8 at L = 10), ttt at L = 30–50 (92 and 46 against 0), and spli at L = 30–50 (291 and 192 against 277 and 180).
- *It does not replace choosing k.* Against F12's best k ≤ 10 it is better in 11 cells and worse in 33.
  - It wins on spli from L = 20 on (L = 50: 192 against 358), where more than 10 terms are needed.
  - It loses where a few longer terms are right: krkp L = 50 3 against 41, ttt L = 30 0 against 92, mush L = 10 8 against 40.
- *ILS against the portfolio,* per run at 150 s: ILS is better in 185 runs, equal in 443, and worse in 152.
- *Post hoc, not run as one method:* the better of F12's best-k run and F13's 2 s ILS run, per seed (152 s in all). It is better than BRCG in 38 cells, equal in 37 and worse in 3 (spli L = 30 and 50, vote L = 50; p = 1·10⁻⁸). It is never worse than best-k alone (11 better, 67 equal).

*Run as one method (kbest6, the draft's TODO).* k = L from the empty start is added as a sixth setting beside k ∈ {2, 3, 5, 8, 10} (random starts, the portfolio). The budget is split equally over the settings and the best training error kept. Run at 150 s, at 2 s and at BRCG's own time per cell, 10 seeds (2,340 runs; `summary/f13_kbest6_cells.csv`, `f13_kbest6_runs.csv`).

| kbest6 against | 150 s | 2 s | BRCG's time |
| --- | --- | --- | --- |
| BRCG (78 cells) | 38 / 37 / 3 (p = 1·10⁻⁸) | 37 / 37 / 4 | 36 / 38 / 4 |
| the five-setting best k at the same budget (F12, F14) | 11 / 64 / 3 | 12 / 64 / 2 | 13 / 63 / 2 |

- *Per limit against BRCG at 150 s* (for `tab:literals`): 5 / 8 / 0 (L = 5), 6 / 7 / 0, 7 / 6 / 0, 8 / 5 / 0, 7 / 5 / 1, 5 / 6 / 2 (L = 50).
- *Over datasets* (mean over the limits of the median errors): lower than BRCG on 10, higher on 1 at 150 s (Wilcoxon p = 0.023 two-sided, 0.012 one-sided); 10 and 2 at 2 s (p = 0.033).
- *The three losses at 150 s:* spli L = 30 (291 against 277) and L = 50 (192 against 180), and vote L = 50 (2 against 0). The five-setting version had 358 on spli from L = 20 on; with the sixth setting it ties BRCG at L = 20 (341).
- *Mean over the 13 sets at L = 50:* 19.5 errors against 32.7 for BRCG and 32.3 for the five settings; 26.3 at 2 s.
- *Which setting wins:* the empty start gives the best model in 141 of 780 runs at 150 s; it costs the other settings a sixth of their time (25 s instead of 30 s), which loses 3 cells against the five-setting version.

**Finding.** Starting from the empty model fixes the large-k failure of F12, needs no code change, and reaches its result in under 2 s. Alone it stalls once the cap is full and only ties BRCG. As one more setting beside k ≤ 10 it gives the strongest DNF search of the study: better than BRCG in 38 of 78 cells and worse in 3, also at 2 s (37 / 37 / 4) and at BRCG's own time (36 / 38 / 4).

### F14 — our error after 2 s, the time column generation takes

**Question.** Dash et al.'s learner (BRCG, F12) stops by itself, after 2.2 s in the median, while our search used its full 150 s. What is our error after 2 s?

**Setup** (`relax/f14_two_seconds.py`, `summary/F14.md`).
- *Reruns.* Each of our arms that F12 compared with BRCG, on the same 78 (dataset, L) cells and 10 seeds, with a budget of 2 s and with BRCG's own measured time in that cell (rounded up to 0.1 s). 4,680 runs.
  - The arms: gates (k = 5), itemsets (k = 5), and itemsets with the budget split over k ∈ {2, 3, 5, 8, 10}.
- *F13's empty start* needs no rerun: its traces give its error at 2 s.
- *BRCG's time.* 33 of 78 cells finish within 2 s and 61 within 5 s; the maximum is 150 s. Our budget counts from the start of the search, after the data are loaded (a few ms); BRCG's includes its setup.

**Results** (training errors, medians over 10 seeds; better / equal / worse for ours against BRCG over 78 cells).

| ours | 2 s | BRCG's time | 150 s (F10/F12) |
| --- | --- | --- | --- |
| gates, k = 5 | 48 / 26 / 4 | 48 / 25 / 5 | 50 / 25 / 3 |
| itemsets, best k ≤ 10 | 32 / 41 / 5 | 32 / 40 / 6 | 35 / 38 / 5 |
| itemsets, k = 5 | 19 / 24 / 35 | 19 / 23 / 36 | 19 / 24 / 35 |
| itemsets, k = L, empty start (F13) | 27 / 33 / 18 | 27 / 33 / 18 | 27 / 34 / 17 |

- *Nearly everything is found in the first 2 s.* The 150 s median is lower than the 2 s median in only 12 of 78 cells for the best-k DNF, and in 26 for the gates.
  - Mean over the 13 sets at L = 50: DNF 33.7 errors at 2 s against 32.3 at 150 s; gates 23.7 against 21.8; BRCG 32.7.
- *Per limit, DNF against BRCG at 2 s:* 4 / 9 / 0 (L = 5), 4 / 8 / 1, 4 / 9 / 0, 8 / 4 / 1, 7 / 5 / 1, 5 / 6 / 2 (L = 50). At 150 s the first three are 5 / 8 / 0, 5 / 7 / 1, 5 / 8 / 0; the last three are unchanged.
- *Over datasets* (mean over the six limits of the median errors), the DNF has the lower mean against BRCG on:
  - 8 datasets at 2 s, higher on 1 (Wilcoxon p = 0.09 two-sided, 0.045 one-sided);
  - 10 at 150 s, higher on 1 (p = 0.042 two-sided, 0.021 one-sided).
  - The gates at 2 s: lower on 10, higher on 1 (p = 0.032).
- *spli,* where more than 10 terms are needed, is the same at 2 s as at 150 s: 358 against BRCG's 180 at L = 50.
- *A check for the draft.* It quotes p = 0.019 for the DNF over datasets at 150 s. The same data give 0.042 with scipy's default two-sided Wilcoxon test (2 zero differences dropped), 0.023 with zeros kept (Pratt), and 0.021 one-sided; none gives 0.019.

**Finding.** Time is not what separates our search from column generation. At 2 s, about BRCG's own time, our gate circuits beat BRCG in 48 of 78 cells and lose in 4, and the best-k DNF wins in 32 and loses in 5. That is within a few cells of the 150 s results. The remaining 148 s improve the median in at most a third of the cells, and by little.

## Audit of 28 December 2026: what changed

An external reproducibility audit (`OmegaPS_experiments_audit.zip`, at commit cdeb5b7) re-ran the correctness checks and re-analysed the committed CSVs.
- *What it confirmed.* The exact relaxation, T1 and the evaluators: 70 of 70 independent oracles, 360 of 360 Rust/Python cross-checks and 468 of 468 X0 replays pass.
- *What it found.* Its findings concern comparability, data provenance and what sizes and certificates mean.
- *What was later.* X3, F4, F5, F6, the X9 rerun and the new Conclusions came after the audited commit.

Below, each finding with what was done and what it changes.

| # | Finding | Action | Effect on the conclusions |
| --- | --- | --- | --- |
| A1 | X9 verifier printed violations but exited 0; the cover-quotient master was not stated | `x9_verify`, `x0_ls_check` and `e0_crosscheck` now exit 1 on any violation (the old X9 driver now fails); the quotient is stated in X9 | None: the rerun bounds pass (0 violations) |
| A2 | X2 / F1: on 10 α circuits the gradient start alone took 150–2,500 s, so 273 X2 and 261 F1 runs ended after the 150 s deadline | Recomputed at a strict 150 s (`err_150s`) on circuits where every gradient run started in time | X2: gradient vs random 1 / 52 / 2 on 55 circuits, not "12 losses, 1 win". The 10 others are a timing failure, and the gradient still ends worse there. F1's new best errors all come from runs within 150 s |
| A3 | X6 / X8 / X1 real data binarised (quintiles, categories, support filter) on the whole table before splitting | `omegaps_relax/encode.py`: encoder fit on training rows only, inner CV parts encoded on their own. Fit on all rows it reproduces `data/x6/*.dat` bit for bit. Rerun on the 18 X6 datasets whose items change: X6, F7, F4 thresholds | **Rerun done; no conclusion changes.** X6: gates +1.44 / +1.63 (CL / RL), m-of-n trees +3.19, all p ≤ 0.005; gradient-itemset trees drop to p = 0.056. F7: tuned CL gates +2.23 (p = 0.012, median +0.09), RL +1.37 (p = 0.07), trees tie at every limit. F4: thresholds against items +2.04 (p_Holm 0.027). The 6 purely nominal datasets and CP4IM are unaffected. X1 test accuracy is labelled descriptive |
| A4 | E6d: the m-of-n configuration also enlarges the hard-pattern pool; fold-level p-values used as if independent | Text corrected; dataset-level p-values quoted | "best tree" is descriptive (dataset-level p = 0.57); F7 is the controlled comparison, and there gates tie |
| A5 | E6d cutoff means compare different fold sets | Matched-fold numbers added | 88.65 % against 88.64 % on 122 matched folds |
| A6 | E5 / E6 omegaps fold accuracies divided by round(N / 10); X4 checklist 125 of 130 folds | `summarize.py` uses exact fold sizes; E5 / E6 tables regenerated; X4 matched means | Mean accuracies move by −0.08 to −0.16 points; checklist comparison 87.6 against 87.0 on matched folds |
| A7 | Sizes count only rules active on training data; CART counted path literals | Stated where sizes are compared; F7 now also records the deployed size (rerun datasets) | CART-5 has 16.2 internal tests, not 77.5; our CL / RL sizes are lower bounds on the deployed model |
| A8 | E13's "64 of 65" is best of 20 runs; 150 s is a soft cap; Gurobi floats compared to integers; X1's grad_full gets B after its fit | Wording corrected (E13, X1); integer rounding of objectives | A median random run matches Gurobi on 57 of 65 (gradient 51); X1's tie favours the gradient |
| A9 | X7: local search searched the full language, greedy / B&B only mined candidates | New arms `lsc-t` / `greedy+lsc-t`: local search over the *same* candidates, mining time charged | Over identical candidates local search beats B&B on 6 of 14 and never loses (−63 to −75 bits); the wider language adds 29–46 bits. Most of the gap is search |
| A10 | E4T: a lower bound is not the observed gap | Wording corrected | Exact representation is impossible with K = 20; the optimum lies between 2.6 % and 16.4 % |
| A11 | X6: monks1–3 are related; rows duplicated after binning | Sensitivity analysis in X6 (monks as one unit: 35 units; and without monks: 34) | Gate and m-of-n gains stay significant (p ≤ 0.013); gradient-itemset trees p = 0.08 |
| B1 | Rust random / prototype patterns and RK moves ignored `--max-items` below 4; warm starts not validated | All generators and RK add / specialise moves respect the cap (the RNG draw is unchanged, so runs with a cap ≥ 4 are bit-identical); a start above the cap is rejected | No experiment used a cap below 4 |
| B2 | `ScoreLS` crashed on an empty swap pool | Guarded | Edge case only |
| B3 | Planted-term "recovery" (E9b, F6) is structural, not functional | Stated in F6 | F6's main measure (planted error reached) is unaffected |
| B4–B6 | Gurobi soft Hamming radius covers A, S / L only; rustfmt / Clippy; E7 repair timing | `cargo fmt` applied; Clippy warnings are style only and left; the others are noted | None |
| C | F2 "no consistent DNF on real data" false for audi, mush, zoo; E8 "with the labels"; F5 H1 burst had no deadline check; `x3_mip` part-B paths | Text corrected; H1 checks the deadline; paths follow `--out` | None on results |

*Not done:* per-run manifests (git SHA, data hash, versions, stage timings) for every headline result, and storing every witness model in the repository. The summaries suffice for the recomputations above, but not for re-verifying every witness.

## Conclusions

*Rewritten on 28 Dec 2026 after X1–X9 and F1–F7; F8–F14 added on 29 Dec. The earlier version credited the gradient with the best start, with scale and with the most promising hybrids; X1, X2, F1, F2, F4 and F6 contradict this.*

1. **The theory holds numerically** (E0, E1, X7, X8).
   - The exact relaxation is exact, and T1 rounding never raises the relaxed loss: this held in all 400 X8 / F4 gradient runs and in X7's lifted chain.
   - The "no rounding gap" property belongs to T1 rounding: plain 0.5 thresholding can still lose badly.
2. **One local search for the whole circuit language decides the final quality** (X1, X2, X7, X8, F1, F2, F5). On MDL rule lists it beats the DS 2018 greedy and branch and bound even when restricted to their own candidate itemsets (X7, audit A9).
   - The search is best-improvement descent with exact move evaluation and restarts.
   - It covers DNF and CNF, rule lists, trees, MDL rule lists, m-of-n gates and scoring systems, on one core and up to 10⁶ rows.
   - Two regimes need two kinds of moves (F2): descent wins on noisy data, Rückert–Kramer's example-driven walk on consistent DNFs.
   - The portfolio of both (F5) is never clearly worse than the better of the two, without noise tuning:
     - real circuits: 0 / 39 / 0 at circuit level;
     - planted DNFs: 227 of 240, against the walk's 229 and descent's 145;
     - X1's large configurations: 3 / 30 / 5 (losses ≤ 0.1 %), and it escapes the poker trap.
   - Gate restarts make m-of-n gates learnable: 349 of 450 planted gates, against the gradient's 237 (F1). Neither the walk extended to gates nor a search over gates for DNFs improves on them (F8).
   - Against BoolXAI, the closest prior local search with m-of-n gates, our search reaches lower training error on 12 of 13 sets, and on 11 of 13 when BoolXAI gets 10× the time (F9). Under the same total-literal limit it wins at every limit from 10 to 50 literals; at 5, BoolXAI ties or wins (F10).
   - Against Dash et al.'s column generation under the same literal limits, our itemset search (choosing k ≤ 10) wins or ties in 73 of 78 cells, losing where more than 10 terms are needed (F12). This holds at 2 s, about BRCG's own time: gates 48 / 26 / 4 and DNF 32 / 41 / 5 against BRCG (F14). Our CL search from random starts fails at large k (≥ 20 patterns under a total cap). Starting from the empty model fixes this and converges in under 2 s, but then stalls: at BRCG's own time (about 2 s) it ties BRCG (27 / 33 / 18), and only adding it to the choice of k beats BRCG clearly: 38 / 37 / 3 at 150 s and 37 / 37 / 4 at 2 s, run as one method (F13 kbest6).
3. **Exact relaxations do not improve the final model** (E13, X1, X2, X7, F4, F6). This is a controlled negative result.
   - Random starts tie gradient starts on the 55 X2 circuits where the gradient start fits in the 150 s budget (1 / 52 / 2). On the other 10 it overruns the budget and still ends worse (X2, corrected after the audit). On the X1 configurations up to 10⁶ rows, 34 of 38 tie, although the gradient pipelines had their fit time on top of the same search budget. Random starts arrive 4–280 times sooner.
   - The lifted MDL start ties a random one (X7).
   - The gradient variants' 0.4–0.6 point lead in X8 was extra time (F4).
   - The gradient's best case is a hard planted DNF fitted with 2k terms and pruned to k (F6). It is better than descent alone (111 against 0 of 120 reach the planted error), but the portfolio reaches it on all 120, at equal time and several times sooner (9 wins, 111 ties, no loss).
4. **MIP solvers stall even from a fair start; a pattern LP gives the only real bounds** (E2, E3, X3, X9).
   - Warm-started from greedy, Gurobi matches the local-search optimum on 35 of 65 circuits (22 proved), but not on the large or α circuits (spli RL-α 574 against 38). That is with 20 min × 16 threads against our 150 s × 1 core; at our budget it matches on 20 (F11).
   - Local-MIP (CP 2024), a local-search MIP solver, on the same MIPs never beats our search on any circuit: it matches it on 12–20 of 65, depending on start and time, and ties Gurobi at equal budget (F11).
   - On the E9 data neither MIP improves its warm start beyond 10⁴ rows, and Gurobi cannot presolve 10⁶ rows in 96 GB.
   - The compact MIP's bounds are 0. The column-generation pattern LP (X9, verified by brute force) gives non-zero bounds on 8 of 13 datasets at K = 5 (7 above Gurobi's) and proves vote optimal at K = 3, but it weakens quickly with K.
5. **m-of-n gates are a representation result, not an accuracy result** (E4, E4T, X5, X6, F7).
   - A k-term DNF provably cannot approximate a balanced m-of-n concept well, and the gap stays under local search (X5).
   - On real data, gates help at fixed k or depth (X6). At equal size they do not: trees with m-of-n tests tie item trees under shared literal limits (F7).
   - With tuned k, the only significant gain is a mean +2.2 points for concept learning (median +0.1), at over twice the literals, from threshold-like concepts (monks2, balance, car). These results hold with training-only binning (audit rerun).
6. **Held-out accuracy is a sanity check, not a selling point** (X4, F7).
   - Tuned local-search rule models reach 90.4–90.6 %, level with RIPPER (90.5) at the same size.
   - Inner-CV tuning of k and λ adds more (1.0–1.7 points on 37 datasets) than any choice of representation or optimiser.
   - Tuned gate circuits beat tuned BoolXAI by 2.6–2.9 points (p ≤ 0.024), but at 3–8 times its literals; itemset circuits tie it (F9). Under shared literal limits (7, 15, 31) BoolXAI ties our trees over items, itemsets and m-of-n tests (F9).
7. **Where exact methods still help** (E6b, X3, E9b).
   - DL8.5 over learned itemsets gives good trees, but not better than over items at equal size (F7).
   - Gurobi from a greedy or local-search start closes small circuits and proves optimality.
   - Overparameterise-and-prune (2k → k) is the only way the relaxation recovers hard planted DNFs (F6), and the portfolio does this without it.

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
- **Follow-up drivers:** `relax/e11_ablation.py`, `e13_ils.py`, `e14_alpha.py`, `e9_prune.py`, `grb_bounds.py` (certificates, cutoff tests, decomposition bound), and new modes in `sweep.py` (e10h, e12), `e6_trees.py` (DL8.5 over mined and gradient itemsets), `e7_cluster.py` (`--method auglag | lagrangian+repair`) and `e5_baselines.py` (checklist, LoH, DiBRL, RuleNaps).
- **Search:** `relax/omegaps_relax/search.py`: swap and permutation moves, `polish_plus`, iterated local search, model size.
- **omegaps (Rust):** the greedy now starts α-gates at α = 1 (`GreedyConfig::soft_alpha_one`); regression test `test_greedy_soft_cl_leaves_trivial_model`. The full test suite passes (174 tests, `cargo test --release --features mip`).
- **HPC:** `hpc/env.sh` now initialises the module system itself: jobs submitted from a non-login shell loaded the system libpython and crashed numpy with a bus error. `hpc/make_cutoff_tasks.py` adds Gurobi cutoff tests.
- **Analysis:** `relax/analysis/summarize.py` (see below), `followups.py` (the follow-up sections), `stats.py` (significance tests, size against accuracy), `e4_theory.py` (E4T), `rulenaps_sanity.py` and `rulenaps_cp4im.py` (E5c-R).

## Reproduce

Runs live in `omegaps-runs/` under the user's `$GLOBALSCRATCH` on both clusters: a checkout of this branch with a `.venv`, `data/` and `results/`. To rebuild the tables:

```bash
source hpc/env.sh                                   # modules + venv
python relax/analysis/summarize.py --results results                     # all, into results/summary/
python relax/analysis/summarize.py --results results --exp E2,E3         # some experiments
python relax/analysis/summarize.py --results results --out reports/summary   # refresh this snapshot
python relax/analysis/e4_theory.py report --results results --out reports/summary
python relax/analysis/stats.py --results results --summary reports/summary   # significance tests
```

Each run writes:
- `progress.md`: runs found against runs planned;
- `E0.md` … `E10.md` and the follow-up sections (`E4T.md` … `E14.md`, `BOUNDS.md`, `STATS.md`): one file per experiment;
- `summary.md`: everything in one file;
- the CSV tables behind each section.
