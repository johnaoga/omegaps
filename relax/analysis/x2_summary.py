#!/usr/bin/env python3
"""X2 summary: move sets x starts on the 65 circuits (results/x2/jobs/*.jsonl).

Reference per circuit: best = the lowest error of any X2 run, together with the E13 / MIP best of
reports/summary/e13_ils.csv when given. For every (start, move set):
  * final error after 150 s: median over the 10 seeds, then gap to best summed over circuits and
    number of circuits whose median reaches best;
  * anytime: fraction of (circuit, seed) runs that are at best after 1, 10, 150 s (time includes
    the start's own CPU time);
  * paired comparisons over circuits (median over seeds): each start vs random within a move set,
    and each move set vs flips within a start; wins / ties / losses and a two-sided sign test.
Also writes x2_runs.csv (one row per run) and x2_by_circuit.csv.

  python relax/analysis/x2_summary.py --results results/x2 --e13 reports/summary/e13_ils.csv \
      --out reports/summary
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

STARTS = ["random", "prototype", "gradient", "wthresh"]
MOVES = ["flips", "swaps", "full", "rk"]
TIMES = [1, 10, 150]


def circ_name(task, soft):
    return task + ("-α" if soft else "")


def err_at(trace, t):
    v = None
    for s, e in trace:
        if s <= t:
            v = e if v is None else min(v, e)
    return v


def sign_test(w, l):
    n = w + l
    return float(stats.binomtest(w, n, 0.5).pvalue) if n else float("nan")


def table(df, fmt=".2f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{r[c]:{fmt}}" if isinstance(r[c], (float, np.floating)) else str(r[c])
                                     for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/x2")
    ap.add_argument("--e13")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    rows = []
    for f in glob.glob(os.path.join(a.results, "jobs", "*.jsonl")):
        for ln in open(f):
            d = json.loads(ln)
            d["circuit"] = circ_name(d["task"], d["soft"])
            for t in TIMES:
                v = err_at(d["trace"], t)
                d[f"err_{t}s"] = v if v is not None else np.nan
            d["start_err"] = d["start_loss"]
            rows.append(d)
    R = pd.DataFrame(rows)
    R["tag"] = R["dataset"] + "_" + R["circuit"]
    assert R["check"].all(), "Python loss != LS loss on some run"
    best = R.groupby("tag")["best_err"].min().rename("x2_best")
    if a.e13 and os.path.exists(a.e13):
        E = pd.read_csv(a.e13)
        E["tag"] = E["dataset"] + "_" + E["circuit"].str.replace("-soft", "-α").str.replace("pdt2", "pdt")
        cols = [c for c in ["grad_ils", "random_ils", "mip_best", "gurobi"] if c in E]
        E["prior_best"] = E[cols].min(axis=1).round()
        best = pd.concat([best, E.set_index("tag")["prior_best"]], axis=1)
        best["best"] = best[["x2_best", "prior_best"]].min(axis=1)
    else:
        best = best.to_frame()
        best["best"] = best["x2_best"]
    R = R.join(best["best"], on="tag")
    R["gap"] = R["best_err"] - R["best"]
    for t in TIMES:
        R[f"at_best_{t}s"] = R[f"err_{t}s"] <= R["best"]
    os.makedirs(a.out, exist_ok=True)
    R.drop(columns=["trace", "model"]).to_csv(os.path.join(a.out, "x2_runs.csv"), index=False)

    med = R.groupby(["tag", "circuit", "start", "moves"]).agg(
        med=("best_err", "median"), best=("best", "first"), runs=("seed", "size"),
        start_med=("start_err", "median"), start_s=("start_s", "median")).reset_index()
    med["gap"] = med["med"] - med["best"]
    med.to_csv(os.path.join(a.out, "x2_by_circuit.csv"), index=False)

    md = ["# X2: move sets × starts on the 65 circuits", "",
          f"{R['tag'].nunique()} circuits, {len(R)} runs (10 seeds, 150 s each including the start's CPU time). "
          "Every LS loss was rechecked in Python (`check`: all true). Reference = lowest error over all X2 runs"
          + (" and the E13 / MIP results." if a.e13 else "."), ""]
    if "prior_best" in best:
        nb = int((best["x2_best"] < best["prior_best"]).sum())
        nw = int((best["x2_best"] > best["prior_best"]).sum())
        md += [f"X2 improves the previous best (E13 ILS / MIP) on {nb} circuits and misses it on {nw}.", ""]

    # 1. overview per (start, moves)
    ov = []
    for (s, m), g in med.groupby(["start", "moves"]):
        rr = R[(R.start == s) & (R.moves == m)]
        ov.append(dict(start=s, moves=m, circuits=len(g), gap_sum=g["gap"].sum(),
                       at_best=int((g["gap"] <= 0).sum()),
                       **{f"runs@best {t}s": rr[f"at_best_{t}s"].mean() for t in TIMES},
                       start_s=rr["start_s"].median()))
    ov = pd.DataFrame(ov)
    ov["start"] = pd.Categorical(ov["start"], STARTS)
    ov["moves"] = pd.Categorical(ov["moves"], MOVES)
    ov = ov.sort_values(["moves", "start"])
    md += ["## Overview", "",
           "gap_sum: sum over circuits of (median final error − best); at_best: circuits whose median reaches best; "
           "runs@best t: fraction of runs at best after t s. RK runs on the 39 itemset circuits only.", "",
           table(ov, ".3f"), ""]

    # 1b. by circuit type
    bt = med.groupby(["circuit", "moves", "start"])["gap"].sum().unstack("start").reindex(columns=STARTS).reset_index()
    md += ["## Gap sum by circuit type", "", table(bt, ".1f"), ""]

    # 2. paired comparisons
    def paired(a_key, b_key, by):
        out = []
        for fix in (MOVES if by == "start" else STARTS):
            for other in (STARTS if by == "start" else MOVES):
                if other == b_key:
                    continue
                if by == "start":
                    A = med[(med.moves == fix) & (med.start == other)].set_index("tag")["med"]
                    B = med[(med.moves == fix) & (med.start == b_key)].set_index("tag")["med"]
                else:
                    A = med[(med.start == fix) & (med.moves == other)].set_index("tag")["med"]
                    B = med[(med.start == fix) & (med.moves == b_key)].set_index("tag")["med"]
                A, B = A.align(B, join="inner")
                if not len(A):
                    continue
                w, t, l = int((A < B).sum()), int((A == B).sum()), int((A > B).sum())
                out.append({("moves" if by == "start" else "start"): fix, by: other, "vs": b_key, "n": len(A),
                            "wins": w, "ties": t, "losses": l, "p_sign": sign_test(w, l),
                            "Δmedian (sum)": float((A - B).sum())})
        return pd.DataFrame(out)

    md += ["## Starts against the random start (median over seeds, per circuit)", "",
           "wins = the start's median error is lower than random's.", "",
           table(paired(None, "random", "start"), ".3g"), "",
           "## Move sets against flips (median over seeds, per circuit)", "",
           table(paired(None, "flips", "moves"), ".3g"), ""]

    # 3. RK vs ours on itemset circuits
    rk = med[med.moves.isin(["rk", "full", "flips"])].pivot_table(index=["tag", "start"], columns="moves",
                                                                   values="med").dropna().reset_index()
    if len(rk):
        w = int((rk["full"] < rk["rk"]).sum())
        l = int((rk["full"] > rk["rk"]).sum())
        md += ["## Rückert–Kramer vs our moves (itemset circuits)", "",
               f"Over {len(rk)} (circuit, start) pairs: full beats RK on {w}, ties {len(rk) - w - l}, loses {l} "
               f"(sign test p = {sign_test(w, l):.3g}); flips beats RK on {int((rk['flips'] < rk['rk']).sum())}, "
               f"loses {int((rk['flips'] > rk['rk']).sum())}.", ""]
        worst = rk.assign(d=rk["rk"] - rk["full"]).sort_values("d", ascending=False).head(10)
        md += ["Largest RK deficits (median errors):", "", table(worst[["tag", "start", "flips", "full", "rk"]], ".1f"), ""]

    # 4. hardest circuits
    hard = med[(med.moves == "full")].pivot_table(index="tag", columns="start", values="gap").reindex(columns=STARTS)
    hard = hard[hard.max(axis=1) > 0].sort_values("random", ascending=False).reset_index()
    md += ["## Circuits where some start misses the best (full moves, median gap)", "",
           table(hard, ".1f") if len(hard) else "None.", ""]
    open(os.path.join(a.out, "X2.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
