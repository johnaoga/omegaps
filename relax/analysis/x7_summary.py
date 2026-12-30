#!/usr/bin/env python3
"""X7 summary: MDL probabilistic rule lists (results/x7/<dataset>.jsonl).

  python relax/analysis/x7_summary.py --results results/x7 --out reports/summary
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

from xstats import table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/x7")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    rows = [json.loads(ln) for f in glob.glob(os.path.join(a.results, "*.jsonl")) for ln in open(f)]
    R = pd.DataFrame(rows)
    R.drop(columns=["rules", "trace"], errors="ignore").to_csv(os.path.join(a.out, "x7_runs.csv"), index=False)
    per = []
    RA = R
    R = R[~R.method.str.contains("lsc")]  # the A9 arms are summarised separately below
    for ds, g in R.groupby("dataset"):
        r = dict(dataset=ds, N=int(g.N.iloc[0]), m=int(g.m.iloc[0]), empty=g.empty_bits.iloc[0])
        for meth in ("greedy-0.05", "greedy-0.1", "bb-0.05", "bb-0.1", "greedy+ls"):
            s = g[g.method == meth]
            r[meth] = s.bits.min() if len(s) else np.nan
            if meth.startswith("bb") and len(s):
                r[meth + " proved"] = bool(s.proved.iloc[0])
        for meth in ("ls", "lifted"):
            s = g[g.method == meth]
            r[meth + " best"] = s.bits.min() if len(s) else np.nan
            r[meth + " median"] = s.bits.median() if len(s) else np.nan
            r[meth + " runs"] = len(s)
        L = g[g.method == "lifted"]
        if len(L):
            r["lifted F(θ)"] = L.F_theta.median()
            r["lifted T1"] = L.F_round.median()
            r["lifted refit"] = L.refit_bits.median()
            r["lifted polish"] = L.polish_bits.median()
            r["T1 ≤ F(θ)"] = bool((L.F_round <= L.F_theta + 1e-6 * L.F_theta.abs().clip(lower=1)).all())
            r["refit ≤ T1"] = bool((L.refit_bits <= L.F_round + 1e-6).all())
        per.append(r)
    P = pd.DataFrame(per).sort_values("dataset")
    P["best"] = P[[c for c in P.columns if c in ("greedy-0.05", "greedy-0.1", "bb-0.05", "bb-0.1", "greedy+ls",
                                                 "ls best", "lifted best")]].min(axis=1)
    md = ["# X7: MDL-scored probabilistic rule lists (Prop. 4 lifting)", "",
          "Score: data bits Σ n_r H(n_r⁺/n_r) with fitted heads + model bits per active rule "
          "(log m + log(N+1) + |r| log m); K = 5 slots, full data. Reconstruction of the DS 2018 criterion "
          "(relax/omegaps_relax/mdl.py). greedy-t / bb-t: PRL greedy and best-first B&B (600 s, greedy incumbent) over "
          "itemsets of 1–3 items with support ≥ t; ls: local search on the refitted score from a random list "
          "(60 s, 10 seeds); lifted: gradient on the lifted F(θ, q) → T1 at fixed q → refit q → polish → ILS "
          "(60 s in total, 10 seeds); greedy+ls: local search from the greedy-0.1 list.", ""]
    cols = ["dataset", "N", "m", "empty", "greedy-0.05", "greedy-0.1", "bb-0.05", "bb-0.05 proved", "bb-0.1",
            "bb-0.1 proved", "greedy+ls", "ls best", "ls median", "lifted best", "lifted median", "best"]
    md += ["## Code length (bits), lower is better", "", table(P[[c for c in cols if c in P]], ".1f"), ""]
    cmp_ = []
    for meth in ("greedy-0.1", "bb-0.1", "bb-0.05", "greedy+ls", "ls median", "lifted median"):
        if meth in P:
            d = P[meth] - P["best"]
            cmp_.append(dict(method=meth, at_best=int((d <= 1e-6).sum()), datasets=int(d.notna().sum()),
                             mean_excess_bits=float(d.mean()),
                             mean_compression=float((1 - P[meth] / P["empty"]).mean())))
    md += ["## Against the best list found (per dataset)", "", table(pd.DataFrame(cmp_), ".3f"), ""]
    if "lifted F(θ)" in P:
        md += ["## Lifted relaxation: chain of the theorem (medians over seeds)", "",
               table(P[["dataset", "lifted F(θ)", "lifted T1", "lifted refit", "lifted polish", "lifted best",
                        "T1 ≤ F(θ)", "refit ≤ T1"]], ".1f"), ""]
    if "ls median" in P and "lifted median" in P:
        w = int((P["lifted median"] < P["ls median"] - 1e-6).sum())
        l_ = int((P["lifted median"] > P["ls median"] + 1e-6).sum())
        md += [f"Lifted gradient start against random start (same 60 s, median over seeds): better on {w}, "
               f"worse on {l_}, equal on {len(P) - w - l_} datasets.", ""]
    # audit A9: the same candidate list for greedy, B&B and local search
    same = []
    for t in ("0.05", "0.1"):
        for ds, g in RA.groupby("dataset"):
            gb = g[g.method == f"greedy-{t}"].bits
            bb = g[g.method == f"bb-{t}"]
            lc = g[g.method == f"lsc-{t}"].bits
            gl = g[g.method == f"greedy+lsc-{t}"].bits
            if not len(lc):
                continue
            same.append(dict(t=t, dataset=ds, greedy=gb.min(), bb=bb.bits.min(), bb_proved=bool(bb.proved.iloc[0]),
                             lsc_best=lc.min(), lsc_median=lc.median(), greedy_lsc=gl.min() if len(gl) else np.nan,
                             ls_full_median=g[g.method == "ls"].bits.median()))
    if same:
        S = pd.DataFrame(same)
        md += ["## Same candidates (audit A9): local search restricted to the greedy / B&B itemsets", "",
               "lsc: local search whose rules are all mined candidates of support ≥ t (1–3 items), random start, "
               "60 s including the mining time, 10 seeds; greedy+lsc: the same from the greedy list. "
               "ls_full: the unrestricted local search above. B&B proved = optimal over the candidates.", "",
               table(S, ".1f"), ""]
        rows = []
        for t, g in S.groupby("t"):
            for m_, ref in (("lsc_median", "greedy"), ("lsc_median", "bb"), ("greedy_lsc", "bb"),
                            ("ls_full_median", "lsc_median")):
                d = g[m_] - g[ref]
                rows.append(dict(t=t, method=m_, vs=ref, better=int((d < -1e-6).sum()), equal=int((d.abs() <= 1e-6).sum()),
                                 worse=int((d > 1e-6).sum()), mean_diff_bits=float(d.mean())))
            pr = g[g.bb_proved]
            rows.append(dict(t=t, method="lsc_best", vs="bb (proved only)", better=int((pr.lsc_best < pr.bb - 1e-6).sum()),
                             equal=int(((pr.lsc_best - pr.bb).abs() <= 1e-6).sum()), worse=int((pr.lsc_best > pr.bb + 1e-6).sum()),
                             mean_diff_bits=float((pr.lsc_best - pr.bb).mean()) if len(pr) else np.nan))
        md += ["Per dataset (bits; better = fewer). ls_full_median vs lsc_median is the benefit of the wider "
               "language at the same search:", "", table(pd.DataFrame(rows), ".1f"), ""]
        S.to_csv(os.path.join(a.out, "x7_same_cands.csv"), index=False)
    open(os.path.join(a.out, "X7.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
