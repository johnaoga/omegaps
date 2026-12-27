#!/usr/bin/env python3
"""X8 summary: CNF rules, scoring systems, learned thresholds (results/x8/jobs/*.json), one table each,
plus the implementation checks (T1 never above F(θ), CNF = 1 - CL identity).

  python relax/analysis/x8_summary.py --results results/x8 --out reports/summary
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

from xstats import table, versus  # noqa: E402

ORDER = {"cnf": ["dnf-ls", "cnf-ls", "cnf-grad"],
         "score": ["score-ls", "score-grad", "gate-ls", "lr-round", "lr"],
         "thresh": ["thr-ls", "thr-grad", "items-ls", "cart3", "cart5"]}
TITLE = {"cnf": "CNF rules (k = 5 clauses) against DNF rules (k = 5 terms), 13 CP4IM sets",
         "score": "Scoring systems (weights 0–3, ≤ 10 items) against an α-gate (weights 0/1) and rounded logistic "
                  "regression, 13 CP4IM sets",
         "thresh": "Learned thresholds (k = 5 patterns, cuts = training deciles) against fixed quintile items and CART, "
                   "14 numeric OpenML sets"}
VS = {"cnf": ("cnf-ls", ["dnf-ls", "cnf-grad"]), "score": ("score-ls", ["gate-ls", "lr-round", "score-grad", "lr"]),
      "thresh": ("thr-ls", ["items-ls", "cart3", "cart5", "thr-grad"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/x8")
    ap.add_argument("--out", default="reports/summary")
    ap.add_argument("--f4", action="store_true", help="F4: equal-time rerun (results/f4); gradient against local search")
    a = ap.parse_args()
    name = "F4" if a.f4 else "X8"
    if a.f4:
        ORDER["score"] = ["score-ls", "score-ls-kick", "score-grad", "gate-ls", "gate-ls-kick", "lr-round", "lr"]
        VS.update({"cnf": ("cnf-grad", ["cnf-ls"]), "score": ("score-grad", ["score-ls", "score-ls-kick"]),
                   "thresh": ("thr-grad", ["thr-ls", "items-ls"])})
    rows = []
    for f in glob.glob(os.path.join(a.results, "jobs", "*.json")):
        d = json.load(open(f))
        for r in d["rows"]:
            r = {k: v for k, v in r.items() if k not in ("model", "weights", "S")}
            rows.append(dict(part=d["part"], dataset=d["dataset"], fold=d["fold"], **r))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, f"{name.lower()}_folds.csv"), index=False)
    if a.f4:
        md = ["# F4: X8 at equal time", "",
              "10-fold CV (omegaps folds). In every job the gradient variant is fitted first (exact relaxation + T1 "
              "rounding, T_fit s); T = max(30 s, T_fit + 10 s). The gradient variant polishes by local search until T; "
              "every local-search method gets T in total (3 restarts of T/3). *-kick: scoring-system local search with "
              "F1-style gate kicks. Means over folds, then over datasets.", ""]
        if "T" in R:
            md += ["Median T per part (s): " + ", ".join(f"{p} {R[R.part == p]['T'].median():.1f}"
                                                         for p in ("cnf", "score", "thresh") if (R.part == p).any()), ""]
    else:
        md = ["# X8: three more rows of Table 2, run end to end", "",
              "10-fold CV (omegaps folds). Local search: best of 3 seeds × 10 s; gradient: exact relaxation, T1 "
              "rounding, then 10 s of local search. Means over folds, then over datasets.", ""]
    for part in ("cnf", "score", "thresh"):
        S = R[R.part == part]
        if not len(S):
            continue
        ms = [m for m in ORDER[part] if m in S.method.unique()]
        acc = S.pivot_table(index="dataset", columns="method", values="test_acc", aggfunc="mean")[ms]
        tr = S.pivot_table(index="dataset", columns="method", values="train_acc", aggfunc="mean")[ms]
        lit = S.pivot_table(index="dataset", columns="method", values="literals", aggfunc="mean")[ms]
        jobs = S.groupby(["dataset", "fold"]).ngroups
        md += [f"## {TITLE[part]}", "", f"{jobs} (dataset, fold) jobs.", ""]
        T = (100 * acc).round(2)
        T.loc["mean"] = T.mean()
        md += ["Test accuracy (%):", "", table(T.reset_index(), ".2f"), ""]
        smry = pd.DataFrame(dict(method=ms, train_acc=[100 * tr[m].mean() for m in ms],
                                 test_acc=[100 * acc[m].mean() for m in ms], literals=[lit[m].mean() for m in ms]))
        md += ["Means over datasets:", "", table(smry, ".2f"), ""]
        o, bs = VS[part]
        full = acc.dropna()
        if o in full:
            md += [f"{o} against the others (datasets; Wilcoxon + Holm; Bayesian signed-rank, ROPE 1 point):", "",
                   table(versus(full, o, [b for b in bs if b in full]), ".3f"), ""]
        for kk, base in (("score-ls-kick", "score-ls"), ("gate-ls-kick", "gate-ls")):
            if a.f4 and kk in full and base in full:
                md += [f"{kk} against {base}:", "", table(versus(full, kk, [base]), ".3f"), ""]
        G = S[S.method.str.endswith("grad")]
        if len(G) and "F_theta" in G:
            ok = (G.F_round <= G.F_theta + 1e-6 * G.F_theta.abs().clip(lower=1)).mean()
            msg = f"Checks: T1 rounding ended at or below F(θ) in {100 * ok:.1f}% of {len(G)} gradient runs"
            if "identity_gap" in G and G.identity_gap.notna().any():
                msg += f"; largest |F_CNF(θ) − F_CL(θ; 1−X, 1−y)| = {G.identity_gap.max():.2e}"
            md += [msg + ".", ""]
    open(os.path.join(a.out, f"{name}.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
