#!/usr/bin/env python3
"""Full tables for the supplement, formatted as LaTeX from the summary files (reports/summary).

Writes reports/supplement/tables.tex (sections to \\input into supplement.tex; needs booktabs and longtable)
and reports/supplement/tables_standalone.tex (the same in a minimal document, to check that it compiles).

  python relax/analysis/supplement_tables.py                       # from reports/summary
  python relax/analysis/supplement_tables.py --e1-results results/e1   # also (re)writes e1_by_circuit.csv

Contents (by content; the main paper's table numbers are not assumed):
  S1  the 13 CP4IM datasets; S2 the 24 added OpenML datasets (X6); S3 the 38 large configurations (X1)
  S4  rounding gap per circuit (E1, the per-circuit form of the rounding-gap table)
  S5  training errors on all 65 circuits: search and gradient (E13, X2, X3 greedy, F5/F1 search at 150 s)
  S6  the 65 circuits: MIP solvers (E13 cold, X3 warm, F11 equal budget, Local-MIP)
  S7  the 65 circuits: starts of the local search (X2, all moves), median and best over 10 seeds
  S8  search on CP4IM (F5): descent, Rueckert-Kramer, hybrids, per circuit
  S9  the tuned noise settings of Rueckert-Kramer's walk (F2, reused by F5)
  S10 depth-3 itemset trees (E6c), the runs behind the tic-tac-toe appendix
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))

CIRC = {"cl": "CL", "rl": "RL", "pdt": "PDT", "cl-soft": r"CL-$\alpha$", "rl-soft": r"RL-$\alpha$",
        "cl_soft": r"CL-$\alpha$", "rl_soft": r"RL-$\alpha$"}
CORDER = ["cl", "rl", "pdt", "cl-soft", "rl-soft"]


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def num(v, nd=0, bold=False, star=False):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "--"
    v = float(v)
    if nd == 0:
        s = f"{v:,.1f}" if abs(v - round(v)) > 1e-3 else f"{int(round(v)):,}"  # MIP objectives: 38.9999998
    else:
        s = f"{v:,.{nd}f}"
    s = s.replace(",", "{,}")
    if bold:
        s = r"\textbf{" + s + "}"
    if star:
        s += r"$^{*}$"
    return s


def longtable(cols, head, rows, caption, label, size=r"\small", sep="4pt"):
    out = [r"\begin{" + "small" + "}" if size == r"\small" else r"\begin{footnotesize}",
           r"\setlength{\tabcolsep}{" + sep + "}", r"\begin{longtable}{@{}" + cols + "@{}}",
           r"\caption{" + caption + r"}\label{" + label + r"}\\", r"\toprule", head + r"\\", r"\midrule",
           r"\endfirsthead", r"\toprule", head + r"\\", r"\midrule", r"\endhead",
           r"\bottomrule", r"\endlastfoot"]
    out += [r + r"\\" for r in rows]
    out += [r"\end{longtable}", r"\end{small}" if size == r"\small" else r"\end{footnotesize}", ""]
    return "\n".join(out)


def circ_key(tag):
    d, c = tag.split("_", 1)
    c = c.replace("_soft", "-soft")
    return d, CORDER.index(c), c


# ----------------------------------------------------------------------------------------------- datasets
def s1_cp4im(a):
    from omegaps_relax import data as D

    rows = []
    for p in sorted(glob.glob(os.path.join(a.data, "cp4im", "*.dat"))):
        X, y = D.load_dat(p)[:2]
        rows.append(f"{esc(os.path.basename(p)[:-4])} & {num(X.shape[0])} & {num(X.shape[1])} & {num(100 * y.mean(), 1)}")
    return (r"\section{Datasets}" + "\n\n" +
            longtable("l r r r", r"dataset & rows & items & positive (\%)", rows,
                      "The 13 CP4IM datasets (binary items as distributed).", "tab:s-cp4im"))


def s2_x6(a):
    rows = []
    for p in sorted(glob.glob(os.path.join(a.data, "x6", "*.json"))):
        r = json.load(open(p))
        rows.append(f"{esc(r['name'])} & {esc(r.get('openml', ''))} & {r.get('version', '')} & {r.get('openml_id', '')} & "
                    f"{num(r['n'])} & {num(r.get('features'))} & {num(r['m'])} & {num(100 * r['pos_rate'], 1)}")
    assert len(rows) == 24, len(rows)
    return longtable("l l r r r r r r", r"name & OpenML name & version & OpenML id & rows & features & items & positive (\%)",
                     rows, r"The 24 OpenML datasets added for the 37-dataset study (X6), binarised like CP4IM "
                     r"(numeric features: quantile bins, fit on each training fold for the cross-validation; "
                     r"items: one per bin or category, as counted on the full table). With the 13 CP4IM sets they make 37.",
                     "tab:s-x6")


def s3_x1(a):
    S = pd.read_csv(os.path.join(a.summary, "x1_by_config.csv"))
    meta = pd.read_csv(os.path.join(a.summary, "x1_data.csv")).set_index("name")
    C = S.drop_duplicates(["family", "data", "task", "k"]).copy()
    assert len(C) == 38, len(C)
    order = {"indep": 0, "corr": 1, "real": 2}
    C = C.assign(o=C.family.map(order)).sort_values(["o", "n", "data", "task", "k"])
    rows = []
    for _, r in C.iterrows():
        if r.family == "real":
            m = meta.loc[r.data]
            src = f"OpenML {int(m.openml_id)}, target {esc(ast.literal_eval(m.target)[0])}"
            tr, te, items, pos = num(m.n_train), num(m.n_test), num(m.m), num(100 * m.pos_rate, 1)
            pl = "--"
        else:
            src = (r"planted 5-term DNF, independent items" if r.family == "indep"
                   else r"planted 5-term DNF, correlated items")
            tr, te, items = num(r.n), "--", ("50" if r.family == "indep" else "100")
            pos, pl = "--", num(r.planted, 2)
        name = r.data.split("_N")[0] if r.family != "real" else r.data
        rows.append(f"{esc(name)} & {src} & {CIRC[r.task]} & {int(r.k)} & {tr} & {te} & {items} & {pos} & {pl} & {num(r.B)}")
    cap = (r"The 38 large configurations of the scale study (X1). Planted: independent items "
           r"(the E9 generator: $m=50$ uniform items, a 5-term DNF, 5\% label noise) or correlated items "
           r"($m=100$ in 10 blocks, Gaussian copula $\rho=0.6$, a 5-term DNF of 4 items per term, 5\% noise); "
           r"``planted'': the planted model's training error (\%). Real: OpenML sets binarised like CP4IM and split "
           r"80/20. $B$: the budget in seconds; 10 seeds per configuration.")
    return longtable("l l l r r r r r r r", r"data & source & task & $k$ & train rows & test rows & items & positive (\%) & planted & $B$ (s)",
                     rows, cap, "tab:s-x1", size=r"\footnotesize", sep="3pt")


# ------------------------------------------------------------------------------------------ E1 per circuit
def e1_by_circuit(results, out):
    R = []
    for p in sorted(glob.glob(os.path.join(results, "*.jsonl"))):
        R += [json.loads(l) for l in open(p) if l.strip()]
    df = pd.DataFrame(R)
    df = df[df["relaxed_obj"].notna()].copy()
    df["lost"] = df["native_round_loss"] > df["relaxed_obj"] + 1e-9
    df["loss_pts"] = 100 * (df["native_round_loss"] - df["relaxed_obj"])
    g = df.groupby(["dataset", "task", "method"]).agg(
        runs=("lost", "size"), relaxed=("relaxed_obj", "mean"), own_round=("native_round_loss", "mean"),
        lost_runs=("lost", "sum"), max_loss_pts=("loss_pts", "max"), t1_round=("t1_round_loss", "mean"),
        polished=("polished_loss", "mean"), polished_best=("polished_loss", "min")).reset_index()
    for c in ("relaxed", "own_round", "t1_round", "polished", "polished_best"):
        g[c] = 100 * g[c]
    g.to_csv(out, index=False)
    return g


def s4_e1(a):
    g = pd.read_csv(os.path.join(a.summary, "e1_by_circuit.csv"))
    meths = ["exact", "naive", "wthresh", "godel", "ste"]
    mlab = dict(exact="exact", naive="naive", wthresh="w.\\ threshold", godel="G\\\"odel", ste="STE")
    rows = []
    for (d, t), q in g.groupby(["dataset", "task"], sort=False):
        q = q.set_index("method")
        best_t1 = q.t1_round.min()
        best_po = q.polished.min()
        for i, mth in enumerate(meths):
            r = q.loc[mth]
            rows.append((f"{esc(d)} & {CIRC[t]}" if i == 0 else " & ") +
                        f" & {mlab[mth]} & {num(r.relaxed, 2)} & {num(r.own_round, 2)} & {int(r.lost_runs)} & "
                        f"{num(max(r.max_loss_pts, 0), 2)} & {num(r.t1_round, 2, bold=abs(r.t1_round - best_t1) < 1e-9)} & "
                        f"{num(r.polished, 2, bold=abs(r.polished - best_po) < 1e-9)} & {num(r.polished_best, 2)}")
    n = int(g.runs.iloc[0])
    cap = (r"Rounding gap per circuit (training data, \% error; mean over " + str(n) + r" seeds, $k=5$, depth-2 trees, "
           r"1{,}000 epochs, prototype initialisation). Relaxed: the relaxed objective $F(\theta)$; rounded: each "
           r"method's own rounding at $\tfrac12$; lost: runs whose error rose when rounded; max loss: the largest rise in "
           r"points; T1: T1 sequential rounding; polished: after T1 and the 1-flip polish (mean, and best over seeds). "
           r"Bold: lowest T1 and polished mean per circuit.")
    return (r"\section{Rounding gap per circuit}" + "\n\n" +
            longtable("l l l r r r r r r r", r"data & task & relaxation & relaxed & rounded & lost & max loss & T1 & polished & best pol.",
                      rows, cap, "tab:s-e1", size=r"\footnotesize", sep="3pt"))


# ------------------------------------------------------------------------------------------ the 65 circuits
def _circuits(a):
    E = pd.read_csv(os.path.join(a.summary, "e13_ils.csv")).set_index("tag")
    X3 = pd.read_csv(os.path.join(a.summary, "x3_runs.csv"))
    X3 = X3[X3.part == "A"].set_index("tag")
    L = pd.read_csv(os.path.join(a.summary, "f11_ls150.csv")).set_index("tag")
    F = pd.read_csv(os.path.join(a.summary, "f11_cells.csv")).set_index("tag")
    X2 = pd.read_csv(os.path.join(a.summary, "x2_by_circuit.csv"))
    X2["tag"] = X2.tag.str.replace("-α", "_soft", regex=False)  # X2 names the alpha circuits cl-α / rl-α
    tags = sorted(E.index, key=circ_key)
    assert len(tags) == 65
    return E, X3, L, F, X2, tags


def best_known(a, E, X3, F, X2):
    """Lowest training error of any single run of any method, per circuit (not of medians)."""
    S = a.summary
    c = [E[["grad_polished", "grad_ils", "random_ils", "highs", "gurobi"]].min(axis=1),
         X3[["constant", "greedy", "highs_w", "grb_w"]].min(axis=1), X2.groupby("tag").best.min(), F.grb_150]
    R = pd.read_csv(os.path.join(S, "f11_runs.csv"))
    c.append(R[R.found.astype(bool)].groupby("tag").train_err.min())
    f1 = pd.read_csv(os.path.join(S, "f1_x2.csv"))
    f1["tag"] = f1.dataset + "_" + f1.task + np.where(f1.soft, "_soft", "")
    c.append(f1.groupby("tag").best_err.min())
    f5 = pd.read_csv(os.path.join(S, "f5_x2.csv"))
    f5["tag"] = f5.dataset + "_" + f5.task
    c.append(f5.groupby("tag").best_err.min())
    return pd.concat(c, axis=1).min(axis=1).round(6)


def s5_search(a):
    E, X3, L, F, X2, tags = _circuits(a)
    BK = best_known(a, E, X3, F, X2)
    rows = []
    for t in tags:
        e, x = E.loc[t], X3.loc[t]
        d, _, c = circ_key(t)
        vals = [x.constant, x.greedy, e.grad_polished, e.grad_ils, e.random_ils, e.random_ils_median, L.loc[t, "ls_150"]]
        best = BK[t]
        cells = [num(v, bold=abs(float(v) - best) < 1e-9) for v in vals[:5]] + [num(vals[5]), num(vals[6])]
        rows.append(f"{esc(d)} & {CIRC[c]} & {num(e.n)} & " + " & ".join(cells) + f" & {num(best)}")
    cap = (r"Training errors on the 65 circuits: search and gradient. Constant: predict the majority class; "
           r"greedy: the omegaps greedy (the MIPs' warm start). Gradient 1-flip: best of 40 runs (4 initialisations "
           r"$\times$ 10 seeds) after T1 rounding and the 1-flip polish. ILS: 150~s of swap, permutation and iterated "
           r"local search from the gradient model or a random model, best of 10 seeds (and median, random start). "
           r"Ours 150~s: the final search at 150~s on one core, median of 10 seeds (itemset circuits: the portfolio "
           r"of descent and walk, F5; $\alpha$-gate circuits: descent with gate restarts, F1). Best known: the lowest "
           r"error of any single run of any method in the study (these columns, the MIPs of the next table, the "
           r"starts and move sets of X2, and the runs of F1 and F5). "
           r"Bold: equal to the best known.")
    head = r"data & circuit & rows & constant & greedy & grad.\ 1-flip & ILS (grad.) & ILS (rand.) & ILS rand.\ med. & ours 150~s & best known"
    return (r"\section{Training errors on all 65 circuits}" + "\n\n" +
            longtable("l l r r r r r r r r r", head, rows, cap, "tab:s-65-search", size=r"\footnotesize", sep="3pt"))


def s6_mip(a):
    E, X3, L, F, X2, tags = _circuits(a)
    rows = []
    for t in tags:
        e, x, f = E.loc[t], X3.loc[t], F.loc[t]
        d, _, c = circ_key(t)
        g150_opt = False
        cells = [num(e.highs), num(e.gurobi, star=bool(e.gurobi_opt)), num(x.highs_w, star=bool(x.highs_opt)),
                 num(x.grb_w, star=bool(x.grb_w_opt)), num(f.grb_150, star=g150_opt), num(f.cold), num(f.warm),
                 num(f.warm20), num(L.loc[t, "ls_150"])]
        rows.append(f"{esc(d)} & {CIRC[c]} & " + " & ".join(cells))
    cap = (r"Training errors on the 65 circuits: MIP solvers. Cold: HiGHS (1~h, 4 threads) and Gurobi (20~min, "
           r"16 threads) from no start. From greedy: warm-started with the greedy model, HiGHS 1~h, Gurobi 20~min "
           r"on 16 threads, and Gurobi 150~s on one thread (our search's budget). Local-MIP 2.0.10 \citep{lin2024}: "
           r"150~s on one core from its own start (cold) or from the greedy model (warm), median of 5 seeds, and "
           r"20~min on one core from greedy (one seed). Ours: as in Table~\ref{tab:s-65-search}. $^{*}$: proved optimal.")
    head = (r"data & circuit & HiGHS cold & Gurobi cold & HiGHS gr. & Gurobi gr. & Gurobi gr.\ 150~s & LMIP cold & LMIP warm & "
            r"LMIP warm 20~min & ours 150~s")
    return longtable("l l r r r r r r r r r", head, rows, cap, "tab:s-65-mip", size=r"\footnotesize", sep="3pt")


def s7_starts(a):
    E, X3, L, F, X2, tags = _circuits(a)
    X = X2[X2.moves == "full"].set_index(["tag", "start"])
    starts = ["random", "gradient", "prototype", "wthresh"]
    rows = []
    for t in tags:
        d, _, c = circ_key(t)
        med = [X.loc[(t, s), "med"] for s in starts]
        bst = [X.loc[(t, s), "best"] for s in starts]
        mm, bb = min(med), min(bst)
        rows.append(f"{esc(d)} & {CIRC[c]} & " + " & ".join(num(v, bold=abs(v - mm) < 1e-9) for v in med) + " & " +
                    " & ".join(num(v, bold=abs(v - bb) < 1e-9) for v in bst))
    cap = (r"Starts of the local search on the 65 circuits (X2): training errors after 150~s per run (the start's CPU "
           r"time included) of iterated local search with all moves, median and best over 10 seeds. Random: a random "
           r"model; gradient: the exact relaxation after T1 rounding; prototype: the prototype initialisation, rounded; "
           r"w.\ threshold: the weighted-threshold relaxation, rounded. Bold: lowest median and lowest best per circuit.")
    head = (r"data & circuit & \multicolumn{4}{c}{median over 10 seeds} & \multicolumn{4}{c}{best of 10 seeds}\\"
            r" & & random & gradient & prototype & w.\ thr. & random & gradient & prototype & w.\ thr.")
    return longtable("l l r r r r r r r r", head, rows, cap, "tab:s-65-starts", size=r"\footnotesize", sep="3pt")


# ------------------------------------------------------------------------------------- F5 and tuned noise
def s8_f5(a):
    F = pd.read_csv(os.path.join(a.summary, "f5_real.csv"))
    M = F.pivot_table(index=["dataset", "task"], columns="method", values="best_err", aggfunc="median")
    meths = ["ours-full", "rk-tuned", "H1", "H2", "P-rot", "P-tuned"]
    rows = []
    for (d, t), r in M.iterrows():
        b = min(r[m] for m in meths)
        rows.append(f"{esc(d)} & {CIRC[t]} & " + " & ".join(num(r[m], bold=abs(r[m] - b) < 1e-9) for m in meths))
    cap = (r"Descent, Rückert--Kramer's walk and their hybrids on CP4IM ($k=5$; F2 protocol: best of 5 restarts "
           r"of 30~s): median training errors over 10 seeds. Descent: best-improvement descent with ILS (all moves). "
           r"RK tuned: the walk with the noise of Table~\ref{tab:s-noise}. H1: ILS whose kicks are bursts of 500 walk "
           r"steps; H2: the walk with an exact descent every 2{,}000 steps; portfolio: alternating time slices of the "
           r"walk and the ILS, with rotating noise (no tuning) or the tuned noise. Bold: lowest median per circuit.")
    head = r"data & circuit & descent & RK tuned & H1 & H2 & portfolio & portfolio, tuned"
    return (r"\section{Local search on CP4IM: descent, walk and hybrids}" + "\n\n" +
            longtable("l l r r r r r r", head, rows, cap, "tab:s-f5"))


def _noise(v):
    v = ast.literal_eval(v) if isinstance(v, str) else v
    return " & ".join(f"{x:g}" for x in v)


def s9_noise(a):
    R = pd.read_csv(os.path.join(a.summary, "f2_real.csv"))
    R = R[R.method == "rk-tuned"]
    rows = []
    for d, q in R.groupby("dataset"):
        u = q.noise.unique()
        assert len(u) == 1, (d, u)
        rows.append(f"{esc(d)} & {_noise(u[0])}")
    P = pd.read_csv(os.path.join(a.summary, "f2_planted.csv"))
    P = P[P.method == "rk-tuned"]
    prow = []
    for (k, m, l, N), q in P.groupby(["k", "m", "l", "N"]):
        for nz, qq in q.groupby("noise"):
            prow.append(f"$k={k}$, $m={m}$, $\\ell={l}$ & {num(N)} & {len(qq)} & {_noise(nz)}")
    cap1 = (r"The tuned noise settings of Rückert--Kramer's walk, real data (CL, $k=5$): $p_{g1}$, $p_{g2}$ "
            r"(generalisation) and $p_s$ (specialisation), each tuned per dataset on $\{0.05, 0.1, 0.25, 0.5\}^3$ "
            r"with short runs on separate seeds. The same settings serve RL and PDT in F5.")
    cap2 = (r"The tuned noise settings, planted DNFs (F2): $k$ terms of $\ell$ items over $m$ items, $N$ rows; tuned "
            r"per problem on separate instances; ``runs'': runs with that setting.")
    return (r"\section{Tuned noise settings}" + "\n\n" +
            longtable("l r r r", r"dataset & $p_{g1}$ & $p_{g2}$ & $p_s$", rows, cap1, "tab:s-noise") +
            longtable("l r r r r r", r"family & $N$ & runs & $p_{g1}$ & $p_{g2}$ & $p_s$", prow, cap2, "tab:s-noise-planted"))


# ------------------------------------------------------------------------------------------------- E6c
def s10_e6c(a):
    C = pd.read_csv(os.path.join(a.summary, "e6c_folds.csv"))
    confs = ["items", "grad", "ig3-topG", "ig10-topG", "random-G", "mined3-all"]
    lab = dict(items="items", grad="+ gradient", **{"ig3-topG": "+ top gain 3\\%", "ig10-topG": "+ top gain 10\\%",
                                                    "random-G": "+ random", "mined3-all": "+ all mined"})
    M = C.pivot_table(index="dataset", columns="config", values="test_acc", aggfunc="mean") * 100
    rows = []
    for d, r in M.iterrows():
        b = max(r[c] for c in confs)
        rows.append(f"{esc(d)} & " + " & ".join(num(r[c], 1, bold=abs(r[c] - b) < 1e-9) for c in confs))
    rows.append(r"\midrule mean & " + " & ".join(num(M[c].mean(), 1) for c in confs))
    cap = (r"Optimal depth-3 trees (DL8.5) over the items and added itemset tests: mean test accuracy (\%) over "
           r"10 folds. + gradient: the itemsets learned by the gradient circuits ($|G|$ per fold); + top gain: the $|G|$ "
           r"mined 2--3-itemsets of highest information gain at support $\ge 3\%$ or $\ge 10\%$; + random: $|G|$ random "
           r"itemsets of the same sizes; + all mined: all mined itemsets (support $\ge 10\%$, top 2{,}000). Bold: best per dataset.")
    T = C[C.dataset == "ttt"].sort_values(["config", "fold"])
    trow = []
    for c in confs:
        q = T[T.config == c]
        trow.append(f"{lab[c]} & {num(q.n_sets.mean(), 1)} & {num(100 * q.train_acc.mean(), 1)} & {num(100 * q.test_acc.mean(), 1)} & "
                    f"{num(100 * q.test_acc.min(), 1)}--{num(100 * q.test_acc.max(), 1)} & {num(q.n_literals.mean(), 1)} & "
                    f"{num(q.itemset_tests.mean(), 1)} & {int(q.timeout.sum())}")
    cap2 = (r"Tic-tac-toe, depth-3 trees, per test pool over the 10 folds: added itemsets, train and test accuracy "
            r"(mean, and the range of test accuracy over folds), literals in the tree, internal nodes that test an "
            r"itemset, and folds that hit the time limit.")
    return (r"\section{Depth-3 itemset trees}" + "\n\n" +
            longtable("l r r r r r r", r"dataset & " + " & ".join(lab[c] for c in confs), rows, cap, "tab:s-e6c") +
            longtable("l r r r r r r r", r"test pool & itemsets & train & test & test range & literals & itemset tests & timeouts",
                      trow, cap2, "tab:s-e6c-ttt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(ROOT, "reports", "summary"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "supplement"))
    ap.add_argument("--e1-results", default=None, help="results/e1: (re)write summary/e1_by_circuit.csv first")
    a = ap.parse_args()
    if a.e1_results:
        e1_by_circuit(a.e1_results, os.path.join(a.summary, "e1_by_circuit.csv"))
    parts = [s1_cp4im(a), s2_x6(a), s3_x1(a), s4_e1(a), s5_search(a), s6_mip(a), s7_starts(a), s8_f5(a),
             s9_noise(a), s10_e6c(a)]
    os.makedirs(a.out, exist_ok=True)
    body = ("%% Generated by relax/analysis/supplement_tables.py from reports/summary; do not edit by hand.\n"
            "%% Needs booktabs and longtable. \\citep{lin2024} refers to Local-MIP (Lin et al., CP 2024).\n\n" +
            "\n".join(parts))
    open(os.path.join(a.out, "tables.tex"), "w").write(body)
    doc = (r"\documentclass[10pt]{article}" "\n" r"\usepackage[letterpaper,margin=0.8in]{geometry}" "\n"
           r"\usepackage{mathptmx}" "\n" r"\usepackage[T1]{fontenc}" "\n" r"\usepackage{amsmath,amssymb}" "\n"
           r"\usepackage{booktabs,longtable}" "\n" r"\usepackage[hidelinks]{hyperref}" "\n"
           r"\providecommand{\citep}[1]{[#1]}" "\n" r"\renewcommand{\thesection}{\Alph{section}}" "\n"
           r"\begin{document}" "\n" r"\input{tables}" "\n" r"\end{document}" "\n")
    open(os.path.join(a.out, "tables_standalone.tex"), "w").write(doc)
    print("wrote", os.path.join(a.out, "tables.tex"))


if __name__ == "__main__":
    main()
