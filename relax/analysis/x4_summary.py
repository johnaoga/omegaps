#!/usr/bin/env python3
"""X4 summary: local-search models with k / lambda chosen by inner CV, against the E5 baselines on the
same omegaps folds (reports/summary/e5_cv_folds.csv).

  python relax/analysis/x4_summary.py --results results/x4 --e5 reports/summary/e5_cv_folds.csv --out reports/summary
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

from xstats import friedman_nemenyi, table, versus  # noqa: E402

BASE = ["ripper", "cart5", "cart3", "corels", "brs", "drnet", "rlnet10", "dibrl", "greedyrl", "checklist", "loh64",
        "grad-exact-cl", "grad-exact-rl", "grad-exact-cl-soft", "omegaps-mip-cl", "omegaps-mip-rl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/x4")
    ap.add_argument("--e5", default="reports/summary/e5_cv_folds.csv")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    rows, grid = [], []
    for f in glob.glob(os.path.join(a.results, "jobs", "*.json")):
        d = json.load(open(f))
        for mode in ("fixed", "cv"):
            if mode in d:
                r = d[mode]
                rows.append(dict(dataset=d["dataset"], fold=d["fold"], method=f"ls-{d['family']}-{mode}",
                                 test_acc=r["test_acc"], train_acc=r["train_acc"], n_literals=r["n_literals"],
                                 n_rules=r["n_patterns"], size=r["size"], lam=r["lam"]))
        grid.append(dict(dataset=d["dataset"], family=d["family"], fold=d["fold"], sel_size=d["sel_size"],
                         sel_lam=d["sel_lam"]))
    R = pd.DataFrame(rows)
    G = pd.DataFrame(grid)
    E = pd.read_csv(a.e5)
    E = E[E.method.isin(BASE)]
    ALL = pd.concat([R, E[["dataset", "fold", "method", "test_acc", "train_acc", "n_literals", "n_rules"]]])
    ALL.to_csv(os.path.join(a.out, "x4_folds.csv"), index=False)
    acc = ALL.pivot_table(index="dataset", columns="method", values="test_acc", aggfunc="mean")
    lit = ALL.pivot_table(index="dataset", columns="method", values="n_literals", aggfunc="mean")
    ours = sorted(R.method.unique())
    md = ["# X4: does better optimisation generalise?", "",
          f"{len(G)} jobs (dataset × family × fold) of {13 * 6 * 10}. Local search (Rust, all moves, random start); "
          "fixed = k 5 (pdt depth 2), λ 0; cv = (k or depth, λ) by stratified 5-fold inner CV, refit best of 3 seeds. "
          "Baselines: E5 on the same omegaps folds.", ""]
    show = ours + [b for b in BASE if b in acc]
    T = (100 * acc[show]).round(1)
    T.loc["mean"] = T.mean()
    md += ["## Mean test accuracy (%)", "", table(T.T.reset_index().rename(columns={"index": "method"}), ".1f"), ""]
    sz = pd.DataFrame(dict(method=show, test_acc=[100 * acc[m].mean() for m in show],
                           literals=[lit[m].mean() if m in lit else np.nan for m in show]))
    md += ["## Accuracy against size (mean over datasets)", "", table(sz.sort_values("literals"), ".2f"), ""]
    full = [m for m in show if acc[m].notna().all()]
    chi, pf, cd, rk = friedman_nemenyi(acc[full])
    md += [f"## Friedman / Nemenyi over {acc[full].shape[0]} datasets, {len(full)} methods", "",
           f"chi2 = {chi:.1f}, p = {pf:.2g}, CD = {cd:.2f} ranks.", "", table(rk, ".2f"), ""]
    for o in [m for m in ("ls-rl-cv", "ls-cl-cv", "ls-rl_a-cv", "ls-cl_a-cv", "ls-pdt-cv") if m in acc]:
        W = versus(acc, o, [b for b in BASE if b in acc])
        md += [f"## {o} against each baseline (datasets; Wilcoxon + Holm; Bayesian signed-rank, ROPE 1 point)", "",
               table(W, ".3f"), ""]
    # fixed vs cv
    fc = []
    for fam in ("cl", "rl", "pdt", "cl_a", "rl_a", "gate10"):
        f_, c_ = f"ls-{fam}-fixed", f"ls-{fam}-cv"
        if f_ in acc and c_ in acc:
            W = versus(acc, c_, [f_])
            W["literals_fixed"] = lit[f_].mean()
            W["literals_cv"] = lit[c_].mean()
            fc.append(W)
    if fc:
        md += ["## Inner CV against the fixed setting", "", table(pd.concat(fc), ".3f"), ""]
    sel = G.groupby(["family", "sel_size", "sel_lam"]).size().rename("folds").reset_index()
    md += ["## Selected (size, λ) counts", "", table(sel, ".1f"), ""]
    # gate10 vs checklist at the same 10-item limit
    if "ls-gate10-cv" in acc and "checklist" in acc:
        cmp_ = pd.DataFrame({"gate10-cv": 100 * acc["ls-gate10-cv"], "gate10-fixed": 100 * acc.get("ls-gate10-fixed"),
                             "checklist": 100 * acc["checklist"],
                             "lit gate10-cv": lit["ls-gate10-cv"], "lit checklist": lit["checklist"]}).reset_index()
        W = versus(acc, "ls-gate10-cv", ["checklist"])
        md += ["## One α-gate (≤ 10 items) against the checklist MIP (≤ 10 items)", "", table(cmp_, ".1f"), "",
               table(W, ".3f"), ""]
    open(os.path.join(a.out, "X4.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
