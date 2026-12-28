#!/usr/bin/env python3
"""Summaries of the follow-up experiments F1-F3 (memo follow-up, Dec 2026). F4 is x8_summary.py --f4.

  python relax/analysis/f_summary.py f1 --root /path/to/runs --out reports/summary
  python relax/analysis/f_summary.py f2 --root ... --out ...
  python relax/analysis/f_summary.py f3 --root ... --out ...
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from xstats import table  # noqa: E402


def jl(pattern):
    return pd.DataFrame([json.loads(ln) for f in sorted(glob.glob(pattern)) for ln in open(f) if ln.strip()])


def sign(a, b):
    """wins (a < b), ties, losses, two-sided sign-test p."""
    w, l_ = int((a < b).sum()), int((a > b).sum())
    t = int(len(a) - w - l_)
    return w, t, l_, (binomtest(w, w + l_).pvalue if w + l_ else 1.0)


def balanced(n, m):
    return 0.25 < m / n <= 0.75


# ----------------------------------------------------------------------------------------- F1
def f1(a):
    md = ["# F1: gate-kick restarts", "",
          "Half of the ILS restarts on α-gate circuits keep the gate and toggle 2–5 items (2 times in 3) or draw a "
          "wide random gate (`omegaps-ls --gate-kick`, commit ee00cd9). Everything else as in X5 / X2.", ""]
    F = jl(os.path.join(a.root, "results/f1/x5/planted/*.jsonl"))
    X5 = jl(os.path.join(a.root, "results/x5/planted/*.jsonl"))
    X5 = X5[X5.learner == "alpha-k1"]
    E4 = pd.read_csv(a.e4)
    E4 = E4[E4.learner == "alpha-k1"]
    rows = []
    if len(F):
        for name, D in (("F1 local search, gate kicks (3 × 20 s)", F), ("X5 local search (3 × 20 s)", X5),
                        ("E4 gradient (15 restarts, ~150 s)", E4)):
            D = D.copy()
            D["bal"] = [balanced(n, m) for n, m in zip(D.n, D.m)]
            for n in (6, 10, 14):
                for bal in (True, False):
                    S = D[(D.n == n) & (D.bal == bal)]
                    rows.append(dict(method=name, n=n, concepts="balanced" if bal else "other",
                                     recovered=int(S.recovered.sum()), runs=len(S),
                                     test_error=S.test_error.mean()))
        R = pd.DataFrame(rows)
        piv = R.assign(cell=R.recovered.astype(str) + " / " + R.runs.astype(str)).pivot_table(
            index=["n", "concepts"], columns="method", values="cell", aggfunc="first").reset_index()
        md += ["## X5 α arm: planted gates recovered (all noise levels, 5 seeds)", "",
               "balanced = 0.25 < m/n ≤ 0.75.", "", table(piv), ""]
        te = R.pivot_table(index=["n", "concepts"], columns="method", values="test_error").reset_index()
        md += ["Mean test error of the α-gate:", "", table(te, ".4f"), ""]
        tot = R.groupby("method")[["recovered", "runs"]].sum()
        md += ["Overall: " + "; ".join(f"{k} {int(v.recovered)} of {int(v.runs)}" for k, v in tot.iterrows()) + ".", ""]
        # paired against X5 per (n, m, noise, seed)
        key = ["n", "m", "noise", "seed"]
        P = F.set_index(key)[["recovered", "test_error"]].join(X5.set_index(key)[["recovered", "test_error"]],
                                                                rsuffix="_x5", how="inner")
        w, t, l_, p = sign(P.test_error, P.test_error_x5)
        md += [f"Paired with X5 on {len(P)} (n, m, noise, seed): lower test error {w}, equal {t}, higher {l_} "
               f"(sign test p = {p:.2g}); recovered by F1 only {int((P.recovered & ~P.recovered_x5).sum())}, "
               f"by X5 only {int((~P.recovered & P.recovered_x5).sum())}.", ""]
        F.to_csv(os.path.join(a.out, "f1_x5.csv"), index=False)
    # X2 gate circuits
    G = jl(os.path.join(a.root, "results/f1/x2/jobs/*.jsonl"))
    if len(G):
        X2 = pd.read_csv(a.x2)
        X2 = X2[X2.soft & X2.moves.isin(["flips", "swaps", "full"])]
        key = ["dataset", "task", "start", "moves"]
        mF = G.groupby(key).best_err.median().rename("F1")
        mX = X2.groupby(key).best_err.median().rename("X2")
        M = pd.concat([mF, mX], axis=1).dropna()
        best = pd.concat([G.groupby(["dataset", "task"]).best_err.min(), X2.groupby(["dataset", "task"]).best_err.min()],
                         axis=1).min(axis=1)
        if a.e13 and os.path.exists(a.e13):
            E = pd.read_csv(a.e13)
            E = E[E.circuit.str.endswith("-soft")]
            E["task"] = E.circuit.str.replace("-soft", "")
            pb = E.set_index(["dataset", "task"])[["grad_ils", "random_ils", "mip_best", "gurobi"]].min(axis=1).round()
            best = pd.concat([best, pb], axis=1).min(axis=1)
        md += ["## X2 α circuits (26 circuits × 10 seeds × 4 starts × 3 move sets, 150 s)", "",
               "Median best error over seeds, F1 (gate kicks) against X2 (same starts, moves, seeds, budget).", ""]
        rows = []
        for (st, mv), S in M.groupby(level=["start", "moves"]):
            w, t, l_, p = sign(S.F1, S.X2)
            bS = best.reindex(S.index.droplevel(["start", "moves"])).to_numpy()
            rows.append(dict(start=st, moves=mv, circuits=len(S), F1_better=w, equal=t, F1_worse=l_, p_sign=p,
                             gap_sum_F1=float((S.F1.to_numpy() - bS).sum()), gap_sum_X2=float((S.X2.to_numpy() - bS).sum()),
                             at_best_F1=int((S.F1.to_numpy() <= bS).sum()), at_best_X2=int((S.X2.to_numpy() <= bS).sum())))
        md += [table(pd.DataFrame(rows), ".3g"), "", "gap_sum: sum over circuits of (median − best known); at_best: "
               "circuits whose median reaches the best known error (min over X2, F1, E13 ILS and Gurobi).", ""]
        # starts under gate kicks: gradient against random
        rows = []
        for mv in ("flips", "swaps", "full"):
            S = mF.xs(mv, level="moves").unstack("start")
            for stt in ("prototype", "gradient", "wthresh"):
                if stt in S and "random" in S:
                    w, t, l_, p = sign(S[stt], S["random"])
                    rows.append(dict(moves=mv, start=stt, vs="random", wins=w, ties=t, losses=l_, p_sign=p))
        md += ["Starts against the random start under gate kicks (median over seeds, 26 circuits):", "",
               table(pd.DataFrame(rows), ".3g"), ""]
        bk = G.groupby(["dataset", "task"]).best_err.min().rename("F1 best")
        old = X2.groupby(["dataset", "task"]).best_err.min().rename("X2 best")
        full = G[(G.moves == "full") & (G.start == "random")].groupby(["dataset", "task"]).best_err.median().rename(
            "F1 random+full median")
        oldm = X2[(X2.moves == "full") & (X2.start == "random")].groupby(["dataset", "task"]).best_err.median().rename(
            "X2 random+full median")
        T = pd.concat([bk, old, best.rename("best known"), full, oldm], axis=1).reset_index()
        T = T.dropna(subset=["F1 best", "F1 random+full median"])
        T = T[(T["F1 best"] != T["X2 best"]) | (T["F1 random+full median"] != T["X2 random+full median"])]
        md += ["Circuits where F1 changes the best or the median (random start, full moves):", "",
               table(T, ".1f"), ""]
        G.drop(columns=["trace", "model"], errors="ignore").to_csv(os.path.join(a.out, "f1_x2.csv"), index=False)
    open(os.path.join(a.out, "F1.md"), "w").write("\n".join(md))
    print("\n".join(md))


# ----------------------------------------------------------------------------------------- F2
def f2(a):
    md = ["# F2: Rückert–Kramer on k-term DNF, tuned and with equal restarts", "",
          "Concept learning only (CL = k-term DNF). RK's noise (pg1, pg2, ps) tuned per problem on {0.05, 0.1, 0.25, "
          "0.5}³ with short runs on separate seeds / instances. Every method: best of 5 independent restarts from "
          "random models with equal time per restart (real: 5 × 30 s; planted: 5 × 12 s, stopped at 0 errors).", ""]
    tune = {}
    for f in glob.glob(os.path.join(a.root, "results/f2/tune/*.json")):
        d = json.load(open(f))
        tune[d["problem"]] = d["best"]
    md += ["Tuned (pg1, pg2, ps): " + ", ".join(f"{k} {tuple(v)}" for k, v in sorted(tune.items())), ""]
    R = jl(os.path.join(a.root, "results/f2/real/*.jsonl"))
    if len(R):
        M = R.pivot_table(index="dataset", columns="method", values="best_err", aggfunc="median")
        md += ["## CP4IM, k = 5 (median best training errors over 10 seeds)", "", table(M.reset_index(), ".1f"), ""]
        rows = []
        for o, b in (("ours-full", "rk-tuned"), ("ours-flips", "rk-tuned"), ("ours-full", "rk-0.25"),
                     ("rk-tuned", "rk-0.25"), ("ours-full", "ours-flips")):
            if o in M and b in M:
                w, t, l_, p = sign(M[o], M[b])
                rows.append(dict(ours=o, vs=b, datasets=len(M), wins=w, ties=t, losses=l_, p_sign=p))
        md += [table(pd.DataFrame(rows), ".3g"), ""]
        P = R.pivot_table(index=["dataset", "seed"], columns="method", values="best_err")
        if {"ours-full", "rk-tuned"} <= set(P):
            w, t, l_, p = sign(P["ours-full"], P["rk-tuned"])
            md += [f"Per (dataset, seed): ours-full better {w}, equal {t}, worse {l_} (p = {p:.2g}).", ""]
        R.to_csv(os.path.join(a.out, "f2_real.csv"), index=False)
    P = jl(os.path.join(a.root, "results/f2/planted/*.jsonl"))
    if len(P):
        P["fam"] = "k" + P.k.astype(str) + " m" + P.m.astype(str) + " l" + P.l.astype(str)
        S = P.pivot_table(index=["fam", "N"], columns="method", values="solved", aggfunc="mean")
        md += ["## Planted k-term DNFs: fraction of instances solved (a consistent k-term DNF found)", "",
               table((S * 100).round(0).reset_index(), ".0f"), ""]
        Tm = P[P.solved].pivot_table(index=["fam", "N"], columns="method", values="t_hit", aggfunc="median")
        md += ["Median seconds to the first consistent DNF (solved instances only):", "",
               table(Tm.reset_index(), ".3g"), ""]
        E = P.pivot_table(index=["fam", "N"], columns="method", values="best_err", aggfunc="median")
        md += ["Median best training errors:", "", table(E.reset_index(), ".1f"), ""]
        tot = P.groupby("method").solved.agg(["sum", "count"])
        md += ["Solved overall: " + "; ".join(f"{k} {int(v['sum'])} of {int(v['count'])}" for k, v in tot.iterrows())
               + ".", ""]
        P.to_csv(os.path.join(a.out, "f2_planted.csv"), index=False)
    open(os.path.join(a.out, "F2.md"), "w").write("\n".join(md))
    print("\n".join(md))


# ----------------------------------------------------------------------------------------- F3
def f3(a):
    md = ["# F3: getting out of the remaining traps", "",
          "Random starts, all moves, original budgets (X1: B; X2: 150 s), gate kicks on α circuits. base = descent + "
          "ILS; kick2 = two patterns per kick; restart = fresh random model after B/10 (X2: 10 s) without a new best; "
          "subpolish = rounds of [ILS on 20,000 rows for B/30, then full-data ILS for B/15].", ""]
    R = jl(os.path.join(a.root, "results/f3/jobs/*.jsonl"))
    if not len(R):
        print("no results")
        return
    X = R[R.kind == "x1"]
    if len(X):
        X = X.assign(cfg=X.data + " " + X.task.str.upper() + " k=" + X.k.astype(str))
        X = X.assign(at_best=X.err <= X.groupby("cfg").err.transform("min") + 1e-9)
        g = X.groupby(["cfg", "variant"])
        T = pd.DataFrame({"median": g.err.median(), "min": g.err.min(), "max": g.err.max(),
                          "seeds_at_best": g.at_best.sum(), "test": g.test.mean()}).reset_index()
        md += ["## X1 real-data traps (training error %, 10 seeds)", "", table(T, ".3f"), "",
               "seeds_at_best: seeds reaching the lowest error of any variant on that configuration.", ""]
        P = X.pivot_table(index=["cfg", "seed"], columns="variant", values="err")
        rows = []
        for v in P.columns:
            if v != "base":
                w, t, l_, p = sign(P[v], P["base"])
                rows.append(dict(variant=v, vs="base", better=w, equal=t, worse=l_, p_sign=p,
                                 mean_diff=float((P[v] - P["base"]).mean())))
        md += ["Per (configuration, seed), against base:", "", table(pd.DataFrame(rows), ".3g"), ""]
    Y = R[R.kind == "x2"]
    if len(Y):
        Y = Y.assign(cfg=Y.data + " " + Y.task.str.upper() + "-α")
        Y = Y.assign(at_best=Y.best_err <= Y.groupby("cfg").best_err.transform("min"))
        g = Y.groupby(["cfg", "variant"])
        T = pd.DataFrame({"median": g.best_err.median(), "min": g.best_err.min(),
                          "seeds_at_best": g.at_best.sum()}).reset_index()
        md += ["## X2 α-circuit traps (training errors, 10 seeds × 150 s)", "", table(T, ".1f"), ""]
        P = Y.pivot_table(index=["cfg", "seed"], columns="variant", values="best_err")
        rows = []
        for v in P.columns:
            if v != "base":
                w, t, l_, p = sign(P[v], P["base"])
                rows.append(dict(variant=v, vs="base", better=w, equal=t, worse=l_, p_sign=p))
        md += ["Per (circuit, seed), against base:", "", table(pd.DataFrame(rows), ".3g"), ""]
    R.drop(columns=["trace", "rounds"], errors="ignore").to_csv(os.path.join(a.out, "f3_runs.csv"), index=False)
    open(os.path.join(a.out, "F3.md"), "w").write("\n".join(md))
    print("\n".join(md))


# ----------------------------------------------------------------------------------------- F5
def f5(a):
    md = ["# F5: hybrids of best-improvement descent and Rückert–Kramer's walk", "",
          "Methods: ours-full = best-improvement descent + ILS (all moves); rk-tuned = RK walk with F2-tuned noise; "
          "rk-0.25 = X2's walk; H1 = ILS whose kicks are adaptively bursts of 500 RK steps or the usual re-draw; "
          "H2 = RK walk with an exact descent every 2000 steps; **P-rot / P-tuned = the memo's portfolio**: "
          "alternating time slices of a persistent RK walk and the ILS (slices doubling every 4 rounds; each walk "
          "slice's best model is descended and handed to the ILS), with rotating noise (no tuning) or the tuned noise. "
          "F2 protocol (real, planted): best of 5 random restarts, equal time per restart (real 5 × 30 s; planted "
          "5 × 12 s, stopped at 0 errors). X2 protocol: one 150 s run from a random start, X2's seeds.", ""]
    HY = ["P-rot", "P-tuned", "H1", "H2"]

    def parent_rows(M, label):
        rows = []
        par = M[["ours-full", "rk-tuned"]].min(axis=1) if {"ours-full", "rk-tuned"} <= set(M) else None
        for h in HY:
            if h not in M:
                continue
            for b in ["better parent", "ours-full", "rk-tuned"]:
                base = par if b == "better parent" else M.get(b)
                if base is None:
                    continue
                w, t, l_, p = sign(M[h], base)
                rows.append(dict(method=h, vs=b, n=len(M), wins=w, ties=t, losses=l_, p_sign=p))
        w, t, l_, p = sign(M["ours-full"], M["rk-tuned"]) if par is not None else (0, 0, 0, 1)
        rows.append(dict(method="ours-full", vs="rk-tuned", n=len(M), wins=w, ties=t, losses=l_, p_sign=p))
        return [f"{label} (fewer errors = win; 'better parent' = min(ours-full, rk-tuned) per row):", "",
                table(pd.DataFrame(rows), ".3g"), ""]

    for mode, title in (("real", "CP4IM, k = 5, CL / RL / PDT, F2 protocol (5 × 30 s)"),
                        ("x2", "The 39 itemset circuits of X2 at X2's budget (1 × 150 s)")):
        R = jl(os.path.join(a.root, f"results/f5/{mode}/*.jsonl"))
        if not len(R):
            continue
        M = R.pivot_table(index=["dataset", "task"], columns="method", values="best_err", aggfunc="median")
        md += [f"## {title}: median best training errors over 10 seeds", "", table(M.reset_index(), ".1f"), ""]
        md += parent_rows(M, "Circuit level, all tasks")
        for task in ["cl", "rl", "pdt"]:
            Mt = M[M.index.get_level_values("task") == task]
            if len(Mt):
                md += parent_rows(Mt, f"Circuit level, {task}")
        P = R.pivot_table(index=["dataset", "task", "seed"], columns="method", values="best_err")
        md += parent_rows(P, "Per (circuit, seed)")
        best = M.min(axis=1)
        md += ["Reaches the best median of all methods: " + "; ".join(
            f"{c} {int((M[c] == best).sum())} of {len(M)}" for c in M.columns) + ".", ""]
        R.to_csv(os.path.join(a.out, f"f5_{mode}.csv"), index=False)
    P = jl(os.path.join(a.root, "results/f5/planted/*.jsonl"))
    if len(P):
        P["fam"] = "k" + P.k.astype(str) + " m" + P.m.astype(str) + " l" + P.l.astype(str)
        S = P.pivot_table(index=["fam", "N"], columns="method", values="solved", aggfunc="mean")
        md += ["## Planted k-term DNFs (the F2 instances): % solved", "", table((S * 100).round(0).reset_index(), ".0f"), ""]
        Tm = P[P.solved].pivot_table(index=["fam", "N"], columns="method", values="t_hit", aggfunc="median")
        md += ["Median seconds to the first consistent DNF (solved instances only):", "", table(Tm.reset_index(), ".3g"), ""]
        E = P.pivot_table(index=["fam", "N"], columns="method", values="best_err", aggfunc="median")
        md += ["Median best training errors:", "", table(E.reset_index(), ".1f"), ""]
        tot = P.groupby("method").solved.agg(["sum", "count"])
        md += ["Solved overall: " + "; ".join(f"{k} {int(v['sum'])} of {int(v['count'])}" for k, v in tot.iterrows())
               + ".", ""]
        Q = P.pivot_table(index=["fam", "N", "inst"], columns="method", values="best_err")
        md += parent_rows(Q, "Per instance (best errors)")
        P.to_csv(os.path.join(a.out, "f5_planted.csv"), index=False)
    fx = sorted(glob.glob(os.path.join(a.root, "results/f5x1/jobs/*.json")))
    if fx:
        F = pd.DataFrame([json.load(open(f)) for f in fx])
        X = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(a.root, "results/x1/jobs/*.json"))])
        X = X[X.method == "rand_ls"].assign(method="ours-full (X1 rand_ls)")
        key = ["family", "data", "task", "k", "seed"]
        cols = key + ["method", "ls_err", "ls_test", "ls_best_s", "n", "n_test"]
        A = pd.concat([F[cols], X[cols]])
        A["method"] = A.method.replace({"hybrid": "P-rot", "walk": "rk-0.25"})
        P = A.pivot_table(index=key, columns="method", values="ls_err")
        C = P.groupby(level=[0, 1, 2, 3]).median()
        md += ["## X1's 38 large configurations at X1's budgets and seeds (one run of B s from a random start)", "",
               "Median best training errors over 10 seeds:", "", table(C.reset_index(), ".1f"), ""]
        rows = []
        base = "ours-full (X1 rand_ls)"
        for h in ("P-rot", "rk-0.25"):
            for lab, M in (("configurations (medians)", C), ("(configuration, seed)", P)):
                w, t, l_, pv = sign(M[h], M[base])
                rows.append(dict(method=h, vs=base, unit=lab, n=len(M), wins=w, ties=t, losses=l_, p_sign=pv))
        md += [table(pd.DataFrame(rows), ".3g"), ""]
        rel = (C["P-rot"] - C[base]) / C[base].clip(lower=1) * 100
        Tt = A.pivot_table(index=key, columns="method", values="ls_test")
        N = A.groupby(key).n_test.first()
        dt = ((Tt["P-rot"] - Tt[base]) / N * 100).dropna()
        B = A.pivot_table(index=key, columns="method", values="ls_best_s").groupby(level=[0, 1, 2, 3]).median()
        md += [f"P-rot against descent, relative training-error difference per configuration: mean {rel.mean():.2f} %, "
               f"min {rel.min():.2f} %, max {rel.max():.2f} %. Test error difference (real data, per run): mean "
               f"{dt.mean():.3f} points, range {dt.min():.2f} to {dt.max():.2f}. Median seconds to the best model: "
               f"P-rot {B['P-rot'].median():.1f}, descent {B[base].median():.1f}, walk {B['rk-0.25'].median():.1f}.", ""]
        A.to_csv(os.path.join(a.out, "f5_x1.csv"), index=False)
    open(os.path.join(a.out, "F5.md"), "w").write("\n".join(md))
    print("\n".join(md))


# ----------------------------------------------------------------------------------------- F6
def f6(a):
    md = ["# F6: the gradient against the hybrid on hard planted DNFs, up to 10⁶ rows", "",
          "Planted k-term DNFs, k = 10 terms of l items (m = 64, l = 8 and m = 100, l = 10), N = 3,200 to 10⁶, "
          "label noise 0 or 5 %, 5 instances per cell. Equal CPU time: both gradient fits run first; T = max(B(N), "
          "slower fit + 0.1 B), B the X1 budget; every method has T in total, a gradient method's fit counts against "
          "it. grad-k: k terms, rounded, then ILS; grad-2k: 2k terms, rounded, pruned greedily to k, then ILS; hybrid: "
          "the F5 portfolio (rotating noise) from random; descent: ILS from random. *reached* = best training error "
          "≤ the planted model's error (0 on clean data).", ""]
    P = jl(os.path.join(a.root, "results/f6/*.jsonl"))
    if not len(P):
        return
    P["fam"] = "m" + P.m.astype(str) + " l" + P.l.astype(str)
    P["noise"] = (100 * P.noise).round().astype(int).astype(str) + " %"
    P["reached"] = P.best_err <= P.planted_error
    P["gap_pct"] = 100 * (P.best_err - P.planted_error) / P.n
    idx = ["fam", "noise", "N"]
    S = P.pivot_table(index=idx, columns="method", values="reached", aggfunc="sum")
    md += ["## Instances reaching the planted error (of 5)", "", table(S.reset_index(), ".0f"), ""]
    G = P.pivot_table(index=idx, columns="method", values="gap_pct", aggfunc="median")
    md += ["## Median excess error over the planted model (% of rows)", "", table(G.reset_index(), ".3f"), ""]
    Tm = P[P.method == "grad-2k"].groupby(idx).agg(T=("T", "median"), fit_2k=("fit_s", "median"))
    Tk = P[P.method == "grad-k"].groupby(idx).fit_s.median().rename("fit_k")
    Ts = P[P.reached].pivot_table(index=idx, columns="method", values="best_s", aggfunc="median")
    Ts.columns = [f"t_reach {c}" for c in Ts.columns]
    md += ["## Time (s): equal budget T, gradient fit times, median time to the best model (instances that reach "
           "the planted error)", "", table(Tm.join(Tk).join(Ts).reset_index(), ".1f"), ""]
    R = P.pivot_table(index=["fam", "noise", "N", "inst"], columns="method", values="best_err")
    rows = []
    for o, b in (("hybrid", "grad-2k"), ("hybrid", "grad-k"), ("hybrid", "descent"), ("grad-2k", "descent"),
                 ("grad-2k", "grad-k")):
        if {o, b} <= set(R):
            Q = R[[o, b]].dropna()
            w, t, l_, p = sign(Q[o], Q[b])
            rows.append(dict(ours=o, vs=b, instances=len(Q), wins=w, ties=t, losses=l_, p_sign=p))
    md += ["Per instance (best errors; fewer = win):", "", table(pd.DataFrame(rows), ".3g"), ""]
    tot = P.groupby("method").reached.agg(["sum", "count"])
    md += ["Reached overall: " + "; ".join(f"{k} {int(v['sum'])} of {int(v['count'])}" for k, v in tot.iterrows()) + ".", ""]
    if "recovered" in P:
        Rc = P.pivot_table(index=idx, columns="method", values="recovered", aggfunc="median")
        md += ["Median planted terms recovered exactly (of 10):", "", table(Rc.reset_index(), ".1f"), ""]
    gk = P[P.method.str.startswith("grad")].groupby("method").apply(
        lambda d: float((d.grad_err <= d.planted_error).mean()), include_groups=False)
    md += ["Gradient alone (after rounding and pruning, before local search) at the planted error: " +
           "; ".join(f"{k} {100 * v:.0f} %" for k, v in gk.items()) + ".", ""]
    P.drop(columns=["trace", "curve"], errors="ignore").to_csv(os.path.join(a.out, "f6_runs.csv"), index=False)
    open(os.path.join(a.out, "F6.md"), "w").write("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["f1", "f2", "f3", "f5", "f6"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--e4", default="reports/summary/e4_planted.csv")
    ap.add_argument("--x2", default="reports/summary/x2_runs.csv")
    ap.add_argument("--e13", default="reports/summary/e13_ils.csv")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    {"f1": f1, "f2": f2, "f3": f3, "f5": f5, "f6": f6}[a.which](a)


if __name__ == "__main__":
    main()
