#!/usr/bin/env python3
"""Significance tests and size against accuracy for the CV experiments (E5, E10, follow-ups).

Reads the tables written by summarize.py (--summary, default <results>/summary) and the raw
E10 / E10h / E12 runs (--results). Writes stats.md and CSVs into --summary.

  1. E5: Friedman test over the 13 datasets (mean test accuracy per dataset and method),
     average ranks with the Nemenyi critical difference (alpha = 0.05), and Wilcoxon signed-rank
     tests (two-sided, over datasets) of the best gradient variants against every baseline,
     Holm-corrected per gradient variant.
  2. E10 (+ E10h hybrid): exact vs weighted threshold vs hybrid, Wilcoxon over datasets (mean
     test accuracy) and over (dataset, fold) pairs (best-of-seeds model per fold), and on the
     seed standard deviation.
  3. Size vs accuracy: literals of the E5 baselines and of the gradient models of E12 (k sweep),
     mean over datasets and folds; Pareto front over (literals, test accuracy).

  python relax/analysis/stats.py --results results
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

MAIN = ["ripper", "brs", "cart5", "cart3", "corels", "drnet", "rlnet10", "rlnet5", "greedyrl",
        "omegaps-greedy-rl", "omegaps-greedy-cl", "checklist", "loh5", "loh64", "dibrl", "dibrl8",
        "rulenaps-car"]
GRAD = ["grad-exact-cl-soft", "grad-exact-rl", "grad-hybrid-rl", "grad-hybrid-cl", "grad-exact-cl",
        "grad-wthresh-rl", "grad-wthresh-cl", "grad-exact-rl-soft"]

OUT = []


def md(s=""):
    OUT.append(s)


def table(df, floatfmt=".2f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) and not pd.isna(v) else
                         ("" if pd.isna(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def jl(pattern):
    rows = []
    for f in glob.glob(pattern):
        for ln in open(f):
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return pd.DataFrame(rows)


def e5_tests(S):
    p = os.path.join(S, "e5_test_acc.csv")
    if not os.path.exists(p):
        md("(no e5_test_acc.csv)")
        return
    acc = pd.read_csv(p).set_index("dataset")
    methods = [m for m in MAIN + GRAD if m in acc.columns]
    partial = [m for m in methods if acc[m].isna().any()]
    if partial:  # a method missing on some dataset would remove that dataset for every method
        md("Left out of the rank test (not run on every dataset): " + ", ".join(partial) + ".")
        methods = [m for m in methods if m not in partial]
    A = acc[methods].dropna()
    md(f"### E5: Friedman / Nemenyi over {len(A)} datasets, {len(methods)} methods")
    chi, pf = stats.friedmanchisquare(*[A[m].values for m in methods])
    K, N = len(methods), len(A)
    q = stats.studentized_range.ppf(0.95, K, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(K * (K + 1) / (6 * N))
    ranks = A.rank(axis=1, ascending=False).mean().sort_values()
    md(f"Friedman chi2 = {chi:.1f}, p = {pf:.2g}. Nemenyi critical difference (alpha = 0.05): CD = {cd:.2f} ranks.")
    best = ranks.iloc[0]
    rk = pd.DataFrame(dict(method=ranks.index, avg_rank=ranks.values, mean_acc=A[ranks.index].mean().values))
    rk["within_CD_of_best"] = rk.avg_rank - best <= cd
    md(table(rk))
    rk.to_csv(os.path.join(S, "stats_e5_ranks.csv"), index=False)
    rows = []
    for g in [m for m in GRAD if m in A.columns]:
        ps, sub = [], []
        for b in [m for m in MAIN if m in A.columns]:
            d = A[g] - A[b]
            try:
                p_ = stats.wilcoxon(A[g], A[b], zero_method="pratt").pvalue
            except ValueError:
                p_ = 1.0
            ps.append(p_)
            sub.append(dict(gradient=g, baseline=b, mean_diff=d.mean(), wins=int((d > 1e-9).sum()),
                            ties=int((d.abs() <= 1e-9).sum()), losses=int((d < -1e-9).sum()), p=p_))
        for r, pa in zip(sub, holm(ps)):
            r["p_holm"] = pa
            rows.append(r)
    W = pd.DataFrame(rows)
    W.to_csv(os.path.join(S, "stats_e5_wilcoxon.csv"), index=False)
    md("Wilcoxon signed-rank over datasets, gradient variant against each baseline (mean_diff in accuracy "
       "points; p_holm: Holm-corrected per gradient variant):")
    md(table(W[W.gradient.isin(["grad-exact-cl-soft", "grad-exact-rl", "grad-hybrid-rl", "grad-hybrid-cl"])],
             floatfmt=".3f"))
    # fold-level (130 pairs), for reference
    fp = os.path.join(S, "e5_cv_folds.csv")
    if os.path.exists(fp):
        F = pd.read_csv(fp).pivot_table(index=["dataset", "fold"], columns="method", values="test_acc")
        rows = []
        for g in ("grad-exact-cl-soft", "grad-exact-rl"):
            for b in ("ripper", "brs", "cart5", "corels", "rlnet10"):
                if g in F and b in F:
                    s = F[[g, b]].dropna()
                    rows.append(dict(gradient=g, baseline=b, n=len(s), mean_diff=100 * (s[g] - s[b]).mean(),
                                     p=stats.wilcoxon(s[g], s[b], zero_method="pratt").pvalue))
        if rows:
            md("Fold-level Wilcoxon (130 dataset x fold pairs; folds of a dataset are not independent):")
            md(table(pd.DataFrame(rows), floatfmt=".3f"))


def e10_tests(R, S):
    d = pd.concat([jl(os.path.join(R, "e10", "*.jsonl")), jl(os.path.join(R, "e10h", "*.jsonl"))], ignore_index=True)
    if not len(d) or "test_loss_final" not in d:
        md("(no E10 runs)")
        return
    d = d[d.test_loss_final.notna()]
    d["test_acc"] = 100 * (1 - d.test_loss_final)
    md("### E10: exact vs weighted threshold (and the hybrid, E10h)")
    # best-of-seeds by training loss per (dataset, task, method, fold)
    sel = d.loc[d.groupby(["dataset", "task", "method", "fold"]).polished_loss.idxmin()]
    rows = []
    for task in ("cl", "rl"):
        per_ds = d[d.task == task].groupby(["dataset", "method"]).test_acc.mean().unstack()
        sd = d[d.task == task].groupby(["dataset", "method", "fold"]).test_acc.std().groupby(["dataset", "method"]).mean().unstack()
        bf = sel[sel.task == task].pivot_table(index=["dataset", "fold"], columns="method", values="test_acc")
        for a_, b_ in (("exact", "wthresh"), ("hybrid", "exact"), ("hybrid", "wthresh")):
            if a_ not in per_ds or b_ not in per_ds:
                continue
            x = per_ds[[a_, b_]].dropna()
            y = bf[[a_, b_]].dropna()
            z = sd[[a_, b_]].dropna()
            rows.append(dict(task=task, a=a_, b=b_, n_datasets=len(x),
                             acc_diff=(x[a_] - x[b_]).mean(), p_datasets=stats.wilcoxon(x[a_], x[b_], zero_method="pratt").pvalue,
                             wins=int((x[a_] > x[b_] + 1e-9).sum()), losses=int((x[a_] < x[b_] - 1e-9).sum()),
                             best_of_seeds_diff=(y[a_] - y[b_]).mean(),
                             p_folds=stats.wilcoxon(y[a_], y[b_], zero_method="pratt").pvalue,
                             seed_sd_diff=(z[a_] - z[b_]).mean(),
                             p_seed_sd=stats.wilcoxon(z[a_], z[b_], zero_method="pratt").pvalue))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(S, "stats_e10.csv"), index=False)
    md("acc_diff: mean over datasets of (a - b) mean test accuracy (points), Wilcoxon over the 13 datasets; "
       "best_of_seeds_diff / p_folds: the model with the lowest training error per fold, 130 paired folds; "
       "seed_sd_diff: mean seed standard deviation (a - b), Wilcoxon over datasets.")
    md(table(T, floatfmt=".3f"))


def size_vs_acc(R, S):
    md("### Size against accuracy")
    rows = []
    fp = os.path.join(S, "e5_cv_folds.csv")
    if os.path.exists(fp):
        F = pd.read_csv(fp)
        b = F.dropna(subset=["n_literals"])
        g = b.groupby("method").agg(test_acc=("test_acc", "mean"), n_literals=("n_literals", "mean"),
                                    n_rules=("n_rules", "mean"))
        for m, r in g.iterrows():
            rows.append(dict(method=m, k=None, test_acc=100 * r.test_acc, n_literals=r.n_literals, n_rules=r.n_rules))
    e12 = jl(os.path.join(R, "e12", "*.jsonl"))
    if len(e12) and "size" in e12:
        e12 = e12[e12.test_loss_final.notna()].copy()
        e12["n_literals"] = e12["size"].map(lambda s: s["n_literals"] if isinstance(s, dict) else np.nan)
        e12["n_rules"] = e12["size"].map(lambda s: s["n_patterns"] if isinstance(s, dict) else np.nan)
        e12["circ"] = e12.task + np.where(e12.soft.fillna(False), "-soft", "")
        sel = e12.loc[e12.groupby(["dataset", "circ", "kk", "fold"]).polished_loss.idxmin()]
        for (c, k), s in sel.groupby(["circ", "kk"]):
            per = s.groupby("dataset").agg(acc=("test_loss_final", lambda v: 100 * (1 - v.mean())),
                                           lit=("n_literals", "mean"), rul=("n_rules", "mean"))
            rows.append(dict(method=f"grad-exact-{c}", k=int(k), test_acc=per.acc.mean(), n_literals=per.lit.mean(),
                             n_rules=per.rul.mean()))
    if not rows:
        md("(no sizes)")
        return
    D = pd.DataFrame(rows).sort_values("n_literals")
    best = -1
    front = []
    for _, r in D.iterrows():
        front.append(r.test_acc > best)
        best = max(best, r.test_acc)
    D["pareto"] = front
    D.to_csv(os.path.join(S, "stats_size_acc.csv"), index=False)
    md("Mean test accuracy and literals (after removing patterns that never act on the training fold; "
       "gradient: best of 5 seeds per fold by training error). pareto: no method has fewer literals and higher accuracy.")
    md(table(D, floatfmt=".2f"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--summary")
    a = ap.parse_args()
    S = a.summary or os.path.join(a.results, "summary")
    md("## Statistical tests and size against accuracy")
    e5_tests(S)
    e10_tests(a.results, S)
    size_vs_acc(a.results, S)
    open(os.path.join(S, "stats.md"), "w").write("\n\n".join(OUT) + "\n")
    print("\n\n".join(OUT))


if __name__ == "__main__":
    main()
