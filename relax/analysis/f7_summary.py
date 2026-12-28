#!/usr/bin/env python3
"""F7 summary: gates against itemsets at equal size with tuned k and lambda (37 datasets).

  python relax/analysis/f7_summary.py --results /path/results/f7 --out reports/summary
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

CP4IM = {"audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"}


def load(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def med(A, a, b):
    d = (A[a] - A[b]).dropna() * 100
    return f"median {d.median():+.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    md = ["# F7: m-of-n gates against itemsets at equal size, k and λ tuned (37 datasets)", "",
          "Outer split: omegaps 10-fold CV. Tests over datasets: Wilcoxon (Holm) and Bayesian signed-rank, "
          "ROPE ±1 point. Accuracies in %; literals = selected items (gates: items in the gate).", ""]
    # ------------------------------------------------------------------ circuits
    C = load(os.path.join(a.results, "circ"))
    rows = []
    for r in C:
        for mode in ("fixed", "cv"):
            m = r[mode]
            rows.append(dict(dataset=r["dataset"], family=r["family"], fold=r["fold"], mode=mode, k=m["k"], lam=m["lam"],
                             test_acc=m["test_acc"], train_acc=m["train_acc"], literals=m["n_literals"],
                             patterns=m["n_patterns"]))
    R = pd.DataFrame(rows)
    if len(R):
        R["method"] = R.family + "-" + R["mode"]
        n_ds = R.dataset.nunique()
        md += [f"## Rule circuits ({len(C)} jobs, {n_ds} datasets): one grid for itemsets and gates, "
               "k ∈ {1, 2, 3, 5, 8, 10}, λ ∈ {0, 0.5, 1, 2}, chosen by 5-fold inner CV", ""]
        A = R.pivot_table(index="dataset", columns="method", values="test_acc", aggfunc="mean")
        L = R.pivot_table(index="dataset", columns="method", values="literals", aggfunc="mean")
        means = pd.DataFrame({"test_acc": A.mean() * 100, "literals": L.mean(),
                              "median_literals": L.median()}).round(2)
        K = R.groupby("method").k.mean().round(2)
        means["mean_k"] = K
        md += ["Means over datasets:", "", table(means.reset_index(), ".2f"), ""]
        for task in ("cl", "rl"):
            md += [f"### {task.upper()}", ""]
            for ours, base in ((f"{task}_a-cv", f"{task}-cv"), (f"{task}_a-fixed", f"{task}-fixed"),
                               (f"{task}-cv", f"{task}-fixed"), (f"{task}_a-cv", f"{task}_a-fixed")):
                if ours in A and base in A:
                    W = versus(A, ours, [base])
                    md += [table(W, ".3f"), f"{ours} − {base}: {med(A, ours, base)} points; literals "
                           f"{L[ours].mean():.1f} against {L[base].mean():.1f}.", ""]
            ours, base = f"{task}_a-cv", f"{task}-cv"
            if ours in A and base in A:
                for lab, sel in (("CP4IM (13)", A.index.isin(CP4IM)), ("X6 OpenML (24)", ~A.index.isin(CP4IM))):
                    W = versus(A[sel], ours, [base])
                    md += [f"{lab}: " + "; ".join(f"Δ {w.mean_diff:+.2f}, {w.wins}/{w.ties}/{w.losses}, p = {w.p:.3g}"
                                                  for w in W.itertuples()), ""]
                d = ((A[ours] - A[base]) * 100).sort_values()
                md += ["Largest gains: " + ", ".join(f"{k} {v:+.1f}" for k, v in d.tail(5)[::-1].items()) +
                       ". Largest losses: " + ", ".join(f"{k} {v:+.1f}" for k, v in d.head(3).items()) + ".", ""]
        md += ["Per-dataset test accuracy (%):", "", table((A * 100).round(2).reset_index(), ".2f"), ""]
        R.to_csv(os.path.join(a.out, "f7_circ.csv"), index=False)
    # ------------------------------------------------------------------ trees
    Tj = load(os.path.join(a.results, "trees"))
    rows = []
    for r in Tj:
        for Lim, fams in r["limits"].items():
            for fam, v in fams.items():
                rows.append(dict(dataset=r["dataset"], fold=r["fold"], limit=int(Lim), family=fam, **v))
    T = pd.DataFrame(rows)
    if len(T):
        md += [f"## Trees under one shared literal limit ({len(Tj)} jobs, {T.dataset.nunique()} datasets)", "",
               "DL8.5 trees; candidate (depth d, test-size cap s) allowed when (2^d − 1) s ≤ L, chosen by 5-fold inner CV "
               "with tests rebuilt on each inner training part. items = single items; sets = + MMRFS itemsets; "
               "mofn = + m-of-n gates of local-search gate circuits.", ""]
        T["test_acc"] = T.test_acc.astype(float)
        found = T.groupby("family").found.mean()
        md += ["Trees found (not timed out without a tree): " + ", ".join(f"{f} {100 * v:.1f} %" for f, v in found.items())
               + ".", ""]
        for Lim in sorted(T.limit.unique()):
            S = T[T.limit == Lim]
            A = S.pivot_table(index="dataset", columns="family", values="test_acc", aggfunc="mean")
            Lt = S.pivot_table(index="dataset", columns="family", values="n_literals", aggfunc="mean")
            Dp = S.groupby("family")[["depth", "cap"]].mean().round(2)
            md += [f"### L = {Lim} literals", "",
                   "Means over datasets: " + "; ".join(
                       f"{f} {100 * A[f].mean():.2f} % ({Lt[f].mean():.1f} literals, mean depth {Dp.loc[f, 'depth']}, "
                       f"mean cap {Dp.loc[f, 'cap']})" for f in A.columns) + ".", ""]
            md += [table(versus(A, "mofn", [b for b in ("items", "sets") if b in A]), ".3f"),
                   f"mofn − items: {med(A, 'mofn', 'items')}; mofn − sets: {med(A, 'mofn', 'sets')}.", ""]
            md += [table(versus(A, "sets", ["items"]), ".3f"), ""]
            share = S[S.family == "mofn"].mofn_tests.fillna(0)
            md += [f"mofn trees that use at least one m-of-n test: {100 * (share > 0).mean():.0f} %.", ""]
        T.to_csv(os.path.join(a.out, "f7_trees.csv"), index=False)
    open(os.path.join(a.out, "F7.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
