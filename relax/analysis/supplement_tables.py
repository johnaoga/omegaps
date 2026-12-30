#!/usr/bin/env python3
"""Full tables for the supplement, formatted as LaTeX from the summary files (reports/summary).

Writes reports/supplement/tables.tex (sections to \\input into supplement.tex; needs booktabs and longtable)
and reports/supplement/tables_standalone.tex (the same in a minimal document, to check that it compiles).

  python relax/analysis/supplement_tables.py                       # from reports/summary
  python relax/analysis/supplement_tables.py --e1-results results/e1   # also (re)writes e1_by_circuit.csv

Contents, following the TODO "supp" of the 29 Dec draft (main.tex); table numbers are that draft's:
  datasets       the 13 CP4IM sets; the 24 added OpenML sets (X6); the 38 large configurations, sources and sizes (X1)
  Table 3        the portfolio against its parents, per unit, all four rows (F5: real 5 x 30 s, one run of 150 s,
                 the 38 configurations, 240 planted instances), and the tuned noise settings (F2)
  Table 4        the relaxation as a start, per unit, all eight rows (X2 strict 150 s and the 10 late-fit gate
                 circuits, F1 gates, X1, F6, X7 MDL lists, F4 CNF / scoring systems / thresholds)
  Figure 3a      the 65 circuits: constant, greedy, MIPs from greedy, the figure's LS reference (X3.md), cold
                 Gurobi and the median random run; and Table 5 per circuit (F11: Gurobi at 150 s, Local-MIP)
  Appendix C     clustering (E7/E7B, 117 settings) and Boolean matrix factorisation (E8, 39 settings)
Every caption's better / equal / worse count is recomputed here and matches the draft's tables.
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


def s6_mip(a):
    E, X3, L, F, X2, tags = _circuits(a)
    BK = best_known(a, E, X3, F, X2)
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
           r"on 16 threads, and Gurobi 150~s on one thread (our search's budget). Local-MIP 2.0.10 \citep{LinZouCai2024}: "
           r"150~s on one core from its own start (cold) or from the greedy model (warm), median of 5 seeds, and "
           r"20~min on one core from greedy (one seed). Ours: our search at 150~s on one core, median of 10 seeds "
           r"(itemset circuits: the portfolio; $\alpha$-gate circuits: descent with gate restarts). $^{*}$: proved optimal.")
    head = (r"data & circuit & HiGHS cold & Gurobi cold & HiGHS gr. & Gurobi gr. & Gurobi gr.\ 150~s & LMIP cold & LMIP warm & "
            r"LMIP warm 20~min & ours 150~s")
    return longtable("l l r r r r r r r r r", head, rows, cap, "tab:s-65-mip", size=r"\footnotesize", sep="3pt")


def s8_f5(a):
    F = pd.read_csv(os.path.join(a.summary, "f5_real.csv"))
    M = F.pivot_table(index=["dataset", "task"], columns="method", values="best_err", aggfunc="median")
    meths = ["ours-full", "rk-tuned", "H1", "H2", "P-rot", "P-tuned"]
    rows = []
    for (d, t), r in M.iterrows():
        b = min(r[m] for m in meths)
        rows.append(f"{esc(d)} & {CIRC[t]} & " + " & ".join(num(r[m], bold=abs(r[m] - b) < 1e-9) for m in meths))
    w, t_, l_ = _wtl(M["P-rot"], np.minimum(M["ours-full"], M["rk-tuned"]))
    cap = (r"Row 1 of Table~3: descent, Rückert--Kramer's walk and their combinations on the 39 CP4IM circuits "
           r"($k=5$; best of 5 restarts "
           r"of 30~s): median training errors over 10 seeds. Descent: best-improvement descent with ILS (all moves). "
           r"RK tuned: the walk with the noise of Table~\ref{tab:s-noise}. H1: ILS whose kicks are bursts of 500 walk "
           r"steps; H2: the walk with an exact descent every 2{,}000 steps; portfolio: alternating time slices of the "
           r"walk and the ILS, with rotating noise (no tuning) or the tuned noise. Bold: lowest median per circuit.")
    head = r"data & circuit & descent & RK tuned & H1 & H2 & portfolio & portfolio, tuned"
    cap += f" Portfolio (rotating) against the better of descent and tuned walk: {w} better, {t_} equal, {l_} worse."
    return longtable("l l r r r r r r", head, rows, cap, "tab:s-portfolio-real")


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
def _wtl(a, b):
    return int((a < b).sum()), int((a == b).sum()), int((a > b).sum())


def _wtl_line(w, t, l_, what):
    return f"Better / equal / worse for {what}: {w} / {t} / {l_}."


# --------------------------------------------------------------------------------- Table 3: the portfolio
def t3_f5x2(a):
    F = pd.read_csv(os.path.join(a.summary, "f5_x2.csv"))
    M = F.pivot_table(index=["dataset", "task"], columns="method", values="best_err", aggfunc="median")
    rows = []
    for (d, t), r in M.iterrows():
        par = min(r["ours-full"], r["rk-tuned"])
        rows.append(f"{esc(d)} & {CIRC[t]} & {num(r['ours-full'])} & {num(r['rk-tuned'])} & {num(par)} & "
                    f"{num(r['P-rot'], bold=r['P-rot'] < par)} & {num(r['rk-0.25'])} & {num(r['H1'])}")
    w, t_, l_ = _wtl(M["P-rot"], np.minimum(M["ours-full"], M["rk-tuned"]))
    cap = (r"Row 2 of Table~3: one run of 150~s per seed on the 39 CP4IM circuits ($k=5$), median training errors "
           r"over 10 seeds. Better parent: the lower of the descent and the tuned walk. Also shown: the walk with "
           r"noise 0.25 and H1 (the descent with walk bursts as kicks). Portfolio against the better parent: "
           f"{w} better, {t_} equal, {l_} worse.")
    return longtable("l l r r r r r r", r"data & circuit & descent & walk, tuned & better parent & portfolio & walk, 0.25 & H1",
                     rows, cap, "tab:s-portfolio-150")


def t3_x1(a):
    F = pd.read_csv(os.path.join(a.summary, "f5_x1.csv"))
    M = F.pivot_table(index=["family", "data", "task", "k"], columns="method", values="ls_err", aggfunc="median")
    d = "ours-full (X1 rand_ls)"
    order = {"indep": 0, "corr": 1, "real": 2}
    M = M.reset_index().assign(o=lambda q: q.family.map(order)).sort_values(["o", "data", "task", "k"])
    rows = []
    for _, r in M.iterrows():
        bp, bd = round(r["P-rot"], 2), round(r[d], 2)
        rows.append(f"{esc(r.data)} & {CIRC[r.task]} & {int(r.k)} & {num(r[d])} & {num(r['P-rot'], bold=bp < bd)} & "
                    f"{num(r['rk-0.25'])}")
    w, t_, l_ = _wtl(M["P-rot"].round(2), M[d].round(2))
    cap = (r"Row 3 of Table~3: the 38 large configurations (sizes in Table~\ref{tab:s-x1}), training errors (rows) at "
           r"the configuration's budget $B$, median over 10 seeds. The parent is the descent (no tuned noise exists "
           r"for these data); the walk with noise 0.25 is shown for reference. Bold: the portfolio is lower. "
           f"{w} better, {t_} equal, {l_} worse for the portfolio.")
    return longtable("l l r r r r", r"data & task & $k$ & descent & portfolio & walk, 0.25", rows, cap, "tab:s-portfolio-x1",
                     size=r"\footnotesize")


def t3_planted(a):
    P = pd.read_csv(os.path.join(a.summary, "f5_planted.csv"))
    meths = ["ours-full", "rk-tuned", "P-rot", "P-tuned", "H1", "H2"]
    S = P.pivot_table(index=["k", "m", "l", "N"], columns="method", values="solved", aggfunc="sum")
    n = P.groupby(["k", "m", "l", "N", "method"]).size().unstack()["P-rot"]
    rows = [f"$k={k}$, $m={m}$, $\\ell={l}$ & {num(N)} & {int(n.loc[(k, m, l, N)])} & " +
            " & ".join(str(int(S.loc[(k, m, l, N), c])) for c in meths) for (k, m, l, N) in S.index]
    rows.append(r"\midrule all & & " + str(int(n.sum())) + " & " + " & ".join(str(int(S[c].sum())) for c in meths))
    W = P.pivot_table(index=["k", "m", "l", "N", "inst"], columns="method", values="best_err")
    w, t_, l_ = _wtl(W["P-rot"], np.minimum(W["ours-full"], W["rk-tuned"]))
    cap = (r"Row 4 of Table~3: noise-free planted DNFs ($k$ terms of $\ell$ items over $m$ uniform items, $N$ rows), "
           r"best of 5 restarts of 12~s, stopped at zero errors; instances solved to zero errors. Descent and tuned "
           r"walk as in Table~\ref{tab:s-portfolio-real}; P: the portfolio with rotating or tuned noise; H1, H2 as "
           r"there. Per instance, the portfolio against the better parent: "
           f"{w} better, {t_} equal, {l_} worse.")
    return longtable("l r r r r r r r r", r"family & $N$ & inst. & descent & walk, tuned & P, rotating & P, tuned & H1 & H2",
                     rows, cap, "tab:s-portfolio-planted")


# ------------------------------------------------------------------------------ Table 4: relaxation start
def t4_x2(a):
    X = pd.read_csv(os.path.join(a.summary, "x2_runs.csv"))
    X = X[X.moves == "full"].copy()
    X["tag"] = X.tag.str.replace("-α", "_soft", regex=False)
    g = X[X.start == "gradient"].groupby("tag").start_s
    late = g.max() > 150
    M = X.pivot_table(index="tag", columns="start", values="err_150s", aggfunc="median")
    B = X.pivot_table(index="tag", columns="start", values="best_err", aggfunc="median")
    rows = []
    for t in sorted(M.index, key=circ_key):
        d, _, c = circ_key(t)
        if late[t]:
            rows.append(f"{esc(d)} & {CIRC[c]} & {num(g.median()[t], 0)} & -- & {num(M.loc[t, 'random'])} & "
                        f"{num(B.loc[t, 'gradient'])} & {num(B.loc[t, 'random'])}")
        else:
            gr, rn = M.loc[t, "gradient"], M.loc[t, "random"]
            rows.append(f"{esc(d)} & {CIRC[c]} & {num(g.median()[t], 0)} & {num(gr, bold=gr < rn)} & "
                        f"{num(rn, bold=rn < gr)} & & ")
    ok = M.index[~late.reindex(M.index).values]
    w, t_, l_ = _wtl(M.loc[ok, "gradient"], M.loc[ok, "random"])
    cap = (r"Row 1 of Table~4 (and the paragraph on gates): iterated local search with all moves from the exact "
           r"relaxation (rounded and polished) or from a random model, median training errors over 10 seeds. Fit: "
           r"median time of the relaxation's fit in seconds. On the " + str(len(ok)) + r" circuits where every fit "
           r"ended within 150~s, both are read at a strict 150~s, fit included (" + f"{w} better, {t_} equal, {l_} worse "
           r"for the relaxation). On the other " + str(int(late.sum())) + r", the fit alone takes longer; their last "
           r"two columns give the final errors with the fit's extra time counted in the relaxation's favour. "
           r"Bold: the lower median.")
    head = (r"data & circuit & fit (s) & \multicolumn{2}{c}{at 150~s} & \multicolumn{2}{c}{fit + 150~s}\\"
            r" & & & relaxation & random & relaxation & random")
    return (r"\section{Exact relaxations as a start (Table~4)}" + "\n\n" +
            longtable("l l r r r r r", head, rows, cap, "tab:s-relax-x2", size=r"\footnotesize"))


def t4_f1(a):
    F = pd.read_csv(os.path.join(a.summary, "f1_x2.csv"))
    F = F[F.moves == "full"]
    M = F.pivot_table(index=["dataset", "task"], columns="start", values="best_err", aggfunc="median")
    S = F[F.start == "gradient"].groupby(["dataset", "task"]).start_s.median()
    rows = []
    for (d, t), r in M.iterrows():
        c = t + "-soft"
        rows.append(f"{esc(d)} & {CIRC[c]} & {num(S[(d, t)], 0)} & {num(r.gradient, bold=r.gradient < r.random)} & "
                    f"{num(r.random, bold=r.random < r.gradient)} & {num(r.prototype)} & {num(r.wthresh)}")
    w, t_, l_ = _wtl(M.gradient, M.random)
    cap = (r"Row 2 of Table~4: the 26 gate circuits, descent with gate restarts and all moves, 150~s after the start "
           r"(the relaxation's fit, in column ``fit'', is not counted, which favours it), median training errors over "
           r"10 seeds, by start; the prototype and weighted-threshold starts are shown for reference. "
           f"{w} better, {t_} equal, {l_} worse for the relaxation against the random start. Bold: the lower of the two.")
    return longtable("l l r r r r r", r"data & circuit & fit (s) & relaxation & random & prototype & w.\ threshold",
                     rows, cap, "tab:s-relax-gates")


def t4_x1(a):
    S = pd.read_csv(os.path.join(a.summary, "x1_by_config.csv"))
    P = S.pivot_table(index=["family", "data", "task", "k"], columns="method", values="err_B")
    T = S.pivot_table(index=["family", "data", "task", "k"], columns="method", values="t_star", dropna=False)
    order = {"indep": 0, "corr": 1, "real": 2}
    P = P.reset_index().assign(o=lambda q: q.family.map(order)).sort_values(["o", "data", "task", "k"]).set_index(
        ["family", "data", "task", "k"])
    rows = []
    for idx, r in P.iterrows():
        f, d, t, k = idx
        g, rn = round(r.grad_full, 2), round(r.rand_ls, 2)
        tt = T.loc[idx] if idx in T.index else None
        rows.append(f"{esc(d)} & {CIRC[t]} & {k} & {num(r.grad_full, 3, bold=g < rn)} & {num(r.rand_ls, 3, bold=rn < g)} & "
                    f"{num(r.grad_mb, 3)} & {num(r.sub2k, 3)} & {num(r.greedy, 3)} & "
                    f"{num(tt.grad_full, 0) if tt is not None and f != 'real' else '--'} & {num(tt.rand_ls, 0) if tt is not None and f != 'real' else '--'}")
    w, t_, l_ = _wtl(P.grad_full.round(2), P.rand_ls.round(2))
    cap = (r"Row 3 of Table~4: the 38 large configurations, training error (\%) at the budget $B$ of "
           r"Table~\ref{tab:s-x1}, median over 10 seeds. Relaxation: full-batch fit, rounding, descent, then $B$ "
           r"seconds of search; random: $B$ seconds of search from a random model; also the mini-batch fit, search on "
           r"a 2{,}000-row subsample, and greedy. Time: median seconds to reach the planted error (planted data). "
           f"At two decimals: {w} better, {t_} equal, {l_} worse for the relaxation against random.")
    head = r"data & task & $k$ & relaxation & random & mini-batch & subsample & greedy & time, relax.\ & time, random"
    return longtable("l l r r r r r r r r", head, rows, cap, "tab:s-relax-x1", size=r"\footnotesize", sep="3pt")


def t4_f6(a):
    F = pd.read_csv(os.path.join(a.summary, "f6_runs.csv"))
    meths = ["grad-2k", "grad-k", "hybrid", "descent"]
    R = F.pivot_table(index=["fam", "noise", "N"], columns="method", values="reached", aggfunc="sum")
    E = F.pivot_table(index=["fam", "noise", "N"], columns="method", values="best_err", aggfunc="median")
    rows = []
    for idx in R.index:
        f, nz, N = idx
        rows.append(f"{esc(f)} & {esc(nz)} & {num(N)} & " + " & ".join(str(int(R.loc[idx, m])) for m in meths) + " & " +
                    " & ".join(num(E.loc[idx, m]) for m in meths))
    Q = F.pivot_table(index=["fam", "N", "noise", "inst"], columns="method", values="best_err")
    w, t_, l_ = _wtl(Q["grad-2k"], Q.hybrid)
    cap = (r"Row 4 of Table~4: hard planted DNFs, 10 terms of $\ell$ items over $m$ items ($m=64,\ell=8$ and "
           r"$m=100,\ell=10$), 5 instances per cell, equal CPU time. grad-2k: the relaxation with $2k$ terms, "
           r"pruned to $k$, then search; grad-k: with $k$ terms; hybrid: the portfolio from a random model; descent: "
           r"the descent alone. Left: instances that reach the planted model's error; right: median final training "
           f"errors. Per instance, grad-2k against the portfolio: {w} better, {t_} equal, {l_} worse.")
    head = (r"family & noise & $N$ & \multicolumn{4}{c}{reached (of 5)} & \multicolumn{4}{c}{median errors}\\"
            r" & & & grad-2k & grad-k & portfolio & descent & grad-2k & grad-k & portfolio & descent")
    return longtable("l l r r r r r r r r r", head, rows, cap, "tab:s-relax-f6", size=r"\footnotesize", sep="3pt")


def t4_x7(a):
    X = pd.read_csv(os.path.join(a.summary, "x7_runs.csv"))
    M = X.pivot_table(index="dataset", columns="method", values="bits", aggfunc="median")
    Bst = X.pivot_table(index="dataset", columns="method", values="bits", aggfunc="min")
    meta = X.groupby("dataset")[["N", "m", "empty_bits"]].first()
    rows = []
    for d, r in M.iterrows():
        rows.append(f"{esc(d)} & {num(meta.loc[d, 'N'])} & {num(meta.loc[d, 'm'])} & {num(meta.loc[d, 'empty_bits'], 1)} & "
                    f"{num(r.get('greedy-0.05'), 1)} & {num(r.get('bb-0.05'), 1)} & {num(r.get('greedy+ls'), 1)} & "
                    f"{num(r.get('ls'), 1)} & {num(r.get('lifted'), 1)} & {num(min(Bst.loc[d].dropna()), 1)}")
    w, t_, l_ = _wtl(M.lifted.round(1), M.ls.round(1))
    cap = (r"Row 5 of Table~4: MDL rule lists ($K=5$ slots, full data), description length in bits, median over "
           r"seeds. Empty: the empty list; greedy and branch and bound of the probabilistic rule lists (threshold "
           r"0.05); greedy + search; search from a random list (60~s); search from the lifted relaxation (60~s); "
           f"best: the lowest found by any run. Lifted against random: {w} better, {t_} equal, {l_} worse.")
    head = r"data & $N$ & $m$ & empty & greedy & B\&B & greedy + search & random + search & lifted + search & best"
    return longtable("l r r r r r r r r r", head, rows, cap, "tab:s-relax-mdl", size=r"\footnotesize", sep="3pt")


def t4_f4(a):
    F = pd.read_csv(os.path.join(a.summary, "f4_folds.csv"))
    A = F.pivot_table(index=["part", "dataset"], columns="method", values="test_acc", aggfunc="mean") * 100
    Lt = F.pivot_table(index=["part", "dataset"], columns="method", values="literals", aggfunc="mean")
    out = []
    for part, g, l, ttl in (("cnf", "cnf-grad", "cnf-ls", "CNF rules ($k=5$)"),
                            ("score", "score-grad", "score-ls-kick", "scoring systems"),
                            ("thresh", "thr-grad", "thr-ls", "learned thresholds")):
        q = A.loc[part].dropna(subset=[g, l])
        rows = []
        for d, r in q.iterrows():
            rows.append(f"{esc(d)} & {num(r[g], 1, bold=r[g] > r[l] + 1e-9)} & {num(r[l], 1, bold=r[l] > r[g] + 1e-9)} & "
                        f"{num(Lt.loc[(part, d), g], 1)} & {num(Lt.loc[(part, d), l], 1)}")
        rows.append(r"\midrule mean & " + f"{num(q[g].mean(), 2)} & {num(q[l].mean(), 2)} & "
                    f"{num(Lt.loc[part][g].mean(), 1)} & {num(Lt.loc[part][l].mean(), 1)}")
        w, t_, l_ = int((q[g] > q[l] + 1e-9).sum()), int(((q[g] - q[l]).abs() <= 1e-9).sum()), int((q[g] < q[l] - 1e-9).sum())
        extra = " with gate restarts" if part == "score" else ""
        cap = (f"Rows 6--8 of Table~4: {ttl}, test accuracy (\\%) and literals, mean over 10 folds; the relaxation "
               f"(fit, T1 rounding, polish) against local search{extra} at equal time. {w} better, {t_} equal, {l_} "
               "worse for the relaxation. Bold: the higher accuracy.")
        out.append(longtable("l r r r r", r"data & relaxation & search & literals, relax. & literals, search", rows, cap,
                             f"tab:s-relax-{part}"))
    return "\n".join(out)


# ------------------------------------------------------------------------------ Figure 3a: MIP solvers
def _x3_ls_best(a):
    """The figure's reference, as X3's summary computed it (column ls_best of its part-A table in X3.md)."""
    t = open(os.path.join(a.summary, "X3.md")).read().split("\n")
    i = next(k for k, l in enumerate(t) if l.startswith("| tag") and "ls_best" in l)
    j = i
    while j < len(t) and t[j].startswith("|"):
        j += 1
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in t[i:j] if not set(l) <= set("|-: ")]
    D = pd.DataFrame(rows[1:], columns=rows[0]).set_index("tag")
    return D.ls_best.astype(float)


def fig3a(a):
    E, X3, L, F, X2, tags = _circuits(a)
    ls_ref = _x3_ls_best(a)
    rmed = E.random_ils_median
    ref = X3.grb_w.round(6)
    n_reach, n_below = int((ref <= ls_ref.reindex(ref.index)).sum()), int((ref < ls_ref.reindex(ref.index)).sum())
    n_med = int((rmed <= E.gurobi.round()).sum())  # MIP objectives are integers up to float noise
    BK = best_known(a, E, X3, F, X2)
    rows = []
    for t in tags:
        e, x = E.loc[t], X3.loc[t]
        d, _, c = circ_key(t)
        rows.append(f"{esc(d)} & {CIRC[c]} & {num(e.n)} & {num(x.constant)} & {num(x.greedy)} & "
                    f"{num(x.highs_w, star=bool(x.highs_opt))} & {num(x.grb_w, star=bool(x.grb_w_opt))} & "
                    f"{num(ls_ref[t])} & {num(e.gurobi, star=bool(e.gurobi_opt))} & {num(rmed[t])} & {num(BK[t])}")
    cap = (r"Figure~3a: training errors on the 65 circuits. Constant: the majority class; greedy: the greedy search of \\citet{Aoga2019}, "
           r"the warm start of both MIPs. From greedy: HiGHS (1~h, 4 threads) and Gurobi (20~min, 16 threads). LS "
           r"best: the reference of the figure, the best model of the iterated local search runs (all starts and move "
           r"sets, 150~s per run; Gurobi reaches it on " + str(n_reach) + r" circuits and ends below it on " + str(n_below) +
           r"). Gurobi cold (20~min, 16 threads) and the median of 10 runs of the search from a random model: the "
           r"median run reaches or beats cold Gurobi on " + str(n_med) + r" of 65. Best known: the lowest error of any "
           r"single run of any method, including the later gate restarts and the portfolio. $^{*}$: proved optimal.")
    head = (r"data & circuit & rows & constant & greedy & HiGHS gr. & Gurobi gr. & LS best & Gurobi cold & "
            r"random, median & best known")
    return (r"\section{MIP solvers on the 65 circuits (Figure~3a, Table~5)}" + "\n\n" +
            longtable("l l r r r r r r r r r", head, rows, cap, "tab:s-fig3a", size=r"\footnotesize", sep="3pt"))


# --------------------------------------------------------------------------- Appendix C: clustering, BMF
def c_e7(a):
    C = pd.read_csv(os.path.join(a.summary, "e7b_best.csv"))
    G = pd.read_csv(os.path.join(a.summary, "e7_clustering.csv")).set_index(["dataset", "k", "min_frac", "objective"])
    M = C.pivot_table(index=["dataset", "objective", "k", "min_frac"], columns="method", values="errors", aggfunc="first")
    Fz = C.pivot_table(index=["dataset", "objective", "k", "min_frac"], columns="method", values="feasible", aggfunc="first")
    rows = []
    for idx, r in M.iterrows():
        d, ob, k, mf = idx
        g = G.loc[(d, k, mf, ob)] if (d, k, mf, ob) in G.index else None
        ge = None
        if g is not None:
            ge = g.grb_errors if pd.notna(g.grb_errors) else (g.grb_obj if ob == "cp2019" else None)
        lr = r["exact-lagrangian+repair"]
        cells = []
        for mth in ("exact-lagrangian", "exact-auglag", "exact-lagrangian+repair"):
            v = r[mth]
            cells.append(num(v) + ("" if bool(Fz.loc[idx, mth]) else r"$^{\dagger}$"))
        rows.append(f"{esc(d)} & {esc(ob)} & {k} & {num(100 * mf, 0)} & " + " & ".join(cells) + " & " +
                    (num(ge, star=bool(g.grb_opt)) if ge is not None and g is not None else "--"))
    feas = int(Fz["exact-lagrangian+repair"].astype(bool).sum())
    cap = (r"Appendix~C, clustering: every row covered by exactly one of $k$ patterns, each cluster at least the "
           r"given share of rows. Objective cp2019: errors \citep{Aoga2019}; desc: errors plus description length. "
           r"Errors of the best of 5 seeds of the exact relaxation with a Lagrangian penalty, an augmented Lagrangian, "
           r"and the Lagrangian with the repair step; $^{\dagger}$: infeasible. Gurobi: 15~min, 16 threads; $^{*}$ "
           f"proved optimal. With the repair, {feas} of {len(M)} settings are feasible.")
    head = r"data & objective & $k$ & min.\ (\%) & Lagrangian & aug.\ Lagrangian & with repair & Gurobi"
    return (r"\section{Clustering and factorisation (Appendix~C)}" + "\n\n" +
            longtable("l l r r r r r r", head, rows, cap, "tab:s-clustering", size=r"\footnotesize"))


def c_e8(a):
    B = pd.read_csv(os.path.join(a.summary, "e8_bmf.csv"))
    rows = []
    for _, r in B.iterrows():
        vals = [r.grad_best, r.asso, r["asso+polish"], r.greedy, r.highs, r.grb_warm]
        b = np.nanmin([v for v in vals if pd.notna(v)])
        rows.append(f"{esc(r.dataset)} & {int(r.k)} & {num(r.cells)} & " +
                    " & ".join(num(v, bold=pd.notna(v) and abs(v - b) < 1e-9) for v in [r.grad_best, r.grad_median]) + " & " +
                    " & ".join(num(v, bold=pd.notna(v) and abs(v - b) < 1e-9) for v in [r.asso, r["asso+polish"], r.greedy]) +
                    f" & {num(r.highs, star=r.highs_opt == 1)} & {num(r.grb_warm, bold=pd.notna(r.grb_warm) and abs(r.grb_warm - b) < 1e-9)} & {num(r.grb_bound)}")
    cap = (r"Appendix~C, Boolean matrix factorisation of the item matrices with $k$ factors: reconstruction errors "
           r"in cells. Relaxation: the exact relaxation, block T1 rounding and block polish, best and median of 5 "
           r"seeds; ASSO \citep{Miettinen2008} with its best $\tau$, and with the same polish; the greedy search of \\citet{Aoga2019} (1~h); "
           r"HiGHS (1~h, small matrices; $^{*}$ proved optimal); Gurobi (15~min) warm-started from the better of the "
           r"relaxation and ASSO + polish, with its final bound. Bold: lowest error.")
    head = r"data & $k$ & cells & relax.\ best & relax.\ med. & ASSO & ASSO + polish & greedy & HiGHS & Gurobi & bound"
    return longtable("l r r r r r r r r r r", head, rows, cap, "tab:s-bmf", size=r"\footnotesize", sep="3pt")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(ROOT, "reports", "summary"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "supplement"))
    ap.add_argument("--e1-results", default=None, help="results/e1: (re)write summary/e1_by_circuit.csv first")
    a = ap.parse_args()
    if a.e1_results:
        e1_by_circuit(a.e1_results, os.path.join(a.summary, "e1_by_circuit.csv"))
    parts = [s1_cp4im(a), s2_x6(a), s3_x1(a),
             r"\section{The portfolio against its parents (Table~3)}" + "\n\n" + s8_f5(a), t3_f5x2(a), t3_x1(a),
             t3_planted(a), s9_noise(a),
             t4_x2(a), t4_f1(a), t4_x1(a), t4_f6(a), t4_x7(a), t4_f4(a),
             fig3a(a), s6_mip(a), c_e7(a), c_e8(a)]
    os.makedirs(a.out, exist_ok=True)
    body = ("%% Generated by relax/analysis/supplement_tables.py from reports/summary; do not edit by hand.\n"
            "%% Needs booktabs and longtable. Citation keys follow the paper's references.bib (LinZouCai2024, Aoga2019, Miettinen2008).\n\n" +
            "\n".join(parts))
    open(os.path.join(a.out, "tables.tex"), "w").write(body)
    doc = (r"\documentclass[10pt]{article}" "\n" r"\usepackage[letterpaper,margin=0.8in]{geometry}" "\n"
           r"\usepackage{mathptmx}" "\n" r"\usepackage[T1]{fontenc}" "\n" r"\usepackage{amsmath,amssymb}" "\n"
           r"\usepackage{booktabs,longtable}" "\n" r"\usepackage[hidelinks]{hyperref}" "\n"
           r"\providecommand{\citep}[1]{[#1]}\providecommand{\citet}[1]{#1}" "\n" r"\renewcommand{\thesection}{\Alph{section}}" "\n"
           r"\begin{document}" "\n" r"\input{tables}" "\n" r"\end{document}" "\n")
    open(os.path.join(a.out, "tables_standalone.tex"), "w").write(doc)
    print("wrote", os.path.join(a.out, "tables.tex"))


if __name__ == "__main__":
    main()
