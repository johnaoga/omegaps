#!/usr/bin/env python3
"""Summary of E6d (results/e6d/*_g*.jsonl), with E6c (results/e6c/*.jsonl) as the reference configs
`items` and `grad` (DL8.5 depth 3, minimum support 1).

Usage: python relax/analysis/e6d_summary.py results reports/summary   -> E6D.md, e6d_folds.csv
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R, dst = sys.argv[1], sys.argv[2]


def load(pattern, skip=("_sets", "_circ")):
    rows = []
    for f in sorted(glob.glob(pattern)):
        if any(s in f for s in skip):
            continue
        for line in open(f):
            r = json.loads(line)
            for k in ("tree", "sets", "trace", "fringe_new_per_round"):
                r.pop(k, None)
            rows.append(r)
    return pd.DataFrame(rows)


A = load(os.path.join(R, "e6d", "*_g*.jsonl"))
B = load(os.path.join(R, "e6c", "*.jsonl"))
if len(B):
    B = B[B.config.isin(["items", "grad", "ig3-topG", "random-G"])].copy()
    B["config"] = B.config.map({"items": "items-d3", "grad": "grad-d3", "ig3-topG": "ig3-topG-d3", "random-G": "random-G-d3"})
    B["train_err"] = np.nan
A = pd.concat([A, B], ignore_index=True)
os.makedirs(dst, exist_ok=True)
A.to_csv(os.path.join(dst, "e6d_folds.csv"), index=False)
ok = A[A.get("error", pd.Series(index=A.index, dtype=object)).isna()] if "error" in A else A
out = ["## E6d — positioning experiments: learned tests for optimal trees", ""]


def md(df, fmt=".1f"):
    try:
        return df.to_markdown(floatfmt=fmt)
    except ImportError:
        return "```\n" + df.to_string() + "\n```"


def pv(d):
    d = d.dropna()
    try:
        return wilcoxon(d).pvalue if len(d) and (d != 0).any() else float("nan")
    except ValueError:
        return float("nan")


def acc_table(cfgs, title, extra_cols=()):
    sub = ok[ok.config.isin(cfgs)]
    if not len(sub):
        return
    te = sub.pivot_table(index="dataset", columns="config", values="test_acc").reindex(columns=[c for c in cfgs if c in set(sub.config)]) * 100
    out.extend([f"### {title}", "", "Test accuracy (%), mean over folds:", "", md(te), "",
                "Mean: " + ", ".join(f"{c} {te[c].mean():.2f}" for c in te.columns), ""])
    for col, lab in extra_cols:
        if col in sub:
            t = sub.pivot_table(index="config", values=col, aggfunc="mean").reindex([c for c in cfgs if c in set(sub.config)])
            out.append(f"{lab}: " + ", ".join(f"{c} {v:.1f}" for c, v in t[col].items()))
    out.append("")
    return te


def compare(te, a, b, fold_level=True):
    if te is None or a not in te or b not in te:
        return
    d = (te[a] - te[b]).dropna()
    s = f"- {a} vs {b}: {d.mean():+.2f} points over {len(d)} datasets (better on {int((d > 0).sum())}, worse on {int((d < 0).sum())}, Wilcoxon p = {pv(d):.3f})"
    if fold_level:
        f = ok[ok.config.isin([a, b])].pivot_table(index=["dataset", "fold"], columns="config", values="test_acc")
        if a in f and b in f:
            s += f"; over {int(f[[a, b]].dropna().shape[0])} folds p = {pv((f[a] - f[b]).dropna()):.3f}"
    out.append(s)


# 1 FRINGE, 2 MMRFS
te = acc_table(["items-d3", "grad-d3", "fringe-dl85", "fringe-cart", "fringe-orig", "mmrfs", "ig3-topG-d3", "random-G-d3"],
               "1-2. FRINGE and MMRFS at the budget |G|",
               [("n_sets", "Extra features (mean)"), ("n_literals", "Literals in node tests (mean)")])
for b in ("fringe-dl85", "fringe-cart", "fringe-orig", "mmrfs", "ig3-topG-d3", "items-d3"):
    compare(te, "grad-d3", b)
fr = ok[ok.config.str.startswith("fringe")]
if len(fr):
    out.append(f"- FRINGE rounds (mean): " + ", ".join(f"{c} {g.fringe_rounds.mean():.1f}" for c, g in fr.groupby("config")))
mm = ok[ok.config == "mmrfs"]
if len(mm):
    out.append(f"- MMRFS support theta* (median over folds): {mm.theta.median():.3f} (range {mm.theta.min():.3f}-{mm.theta.max():.3f}); "
               f"itemsets selected / budget: {mm.n_sets.sum():.0f} / {mm.budget.sum():.0f}")
out.append("")

# 3 guarantee at depth 5
g5 = ok[ok.config.isin(["grad-d5", "grad-d5-ub", "items-d5"])]
if len(g5):
    te = acc_table(["items-d3", "grad-d3", "items-d5", "grad-d5", "grad-d5-ub"], "3. The guarantee at depth 5",
                   [("n_literals", "Literals (mean)")])
    compare(te, "grad-d5", "items-d5")
    for c in ("grad-d5", "grad-d5-ub"):
        x = ok[(ok.config == c)]
        f = x[x.found.fillna(False).astype(bool)]
        viol = f[f.train_err > f.best_hard_circuit_err]
        out.append(f"- {c}: tree found on {len(f)} of {len(x)} folds ({int(x.timeout.fillna(False).sum())} timeouts); training errors <= "
                   f"best k = 5 circuit on {int((f.train_err <= f.best_hard_circuit_err).sum())} of {len(f)}, higher on {len(viol)}"
                   + (f" (all timeouts: {bool(viol.timeout.all())})" if len(viol) else "")
                   + f"; mean training errors tree {f.train_err.mean():.1f} vs circuit {f.best_hard_circuit_err.mean():.1f}")
    out.append("")

# 4 m-of-n columns
te = acc_table(["items-d3", "grad-d3", "mofn-d3", "grad-mofn-d3", "grad-mofn-d5-ub"], "4. m-of-n columns (alpha-gates of the soft circuits)",
               [("n_mofn", "m-of-n columns (mean)"), ("mofn_tests", "m-of-n tests per tree (mean)"), ("n_literals", "Literals (mean)")])
compare(te, "grad-mofn-d3", "grad-d3")
compare(te, "mofn-d3", "items-d3")
if te is not None:
    ig = ok[ok.config == "ig3-topG-d3"].pivot_table(index="dataset", values="test_acc") * 100
    te = te.join(ig.rename(columns={"test_acc": "ig3-topG-d3"}))
    compare(te, "grad-mofn-d3", "ig3-topG-d3")
    compare(te, "mofn-d3", "ig3-topG-d3")
x = ok[ok.config == "grad-mofn-d5-ub"]
if len(x):
    f = x[x.found.fillna(False).astype(bool)]
    out.append(f"- grad-mofn-d5-ub: tree found on {len(f)} of {len(x)} folds; training errors <= best circuit (itemset or alpha) on "
               f"{int((f.train_err <= f.best_circuit_err).sum())} of {len(f)}")
out.append("")

# 5 minimum leaf support
te = acc_table(["items-d3", "items-d3-ms5", "items-d3-ms10", "grad-d3", "grad-d3-ms5", "grad-d3-ms10"], "5. Minimum leaf support")
if te is not None:
    small = te.loc[[d for d in ("hepa", "lymp", "prtu") if d in te.index]]
    out.extend(["hepa, lymp, prtu:", "", md(small), ""])
    compare(te, "grad-d3-ms5", "grad-d3")
    compare(te, "grad-d3-ms10", "grad-d3")
    out.append("")

# 6 circuit error as an upper bound; 7 duplicate columns
cf = ["items-d4", "grad-d4", "grad-d4-ub", "grad-d4-dedup", "items-d5", "grad-d5", "grad-d5-ub"]
x = ok[ok.config.isin(cf)]
if len(x):
    t = x.groupby("config").agg(folds=("fold", "size"), found=("found", "sum"), timeouts=("timeout", "sum"),
                                median_s=("fit_s", "median"), mean_s=("fit_s", "mean"),
                                median_lattice=("lattice_size", "median"), test_acc=("test_acc", lambda v: 100 * v.mean()),
                                removed_dup=("removed_duplicates", "mean"), redundant_tests=("redundant_tests", "sum")).reindex(cf).dropna(how="all")
    out.extend(["### 6-7. Circuit error as an upper bound; duplicate columns", "", md(t), ""])
    to = x[x.timeout.fillna(False).astype(bool)].groupby(["config", "dataset"]).size()
    if len(to):
        out.append("- Timeouts (1,800 s): " + ", ".join(f"{c} {d} {n}" for (c, d), n in to.items()))
    for a, b in (("grad-d4-ub", "grad-d4"), ("grad-d5-ub", "grad-d5"), ("grad-d4-dedup", "grad-d4")):
        p = x[x.config.isin([a, b])].pivot_table(index=["dataset", "fold"], columns="config", values="fit_s")
        if a in p and b in p:
            r = (p[a] / p[b]).replace([np.inf, -np.inf], np.nan).dropna()
            out.append(f"- {a} / {b} fit time: median ratio {r.median():.2f}, faster on {int((r < 0.9).sum())}, slower on "
                       f"{int((r > 1.1).sum())} of {len(r)} folds")
    rt = ok[ok.config.isin(["grad-d3", "grad-d4", "grad-d5", "grad-mofn-d3", "mmrfs"])]
    if "redundant_tests" in rt:
        out.append("- Tests implied by an ancestor, per config (sum over folds): " +
                   ", ".join(f"{c} {int(g.redundant_tests.fillna(0).sum())} of {int(g.n_internal.fillna(0).sum())}" for c, g in rt.groupby("config")))
if "error" in A:
    out += ["", f"Errors: {int(A.error.notna().sum())} rows"]
open(os.path.join(dst, "E6D.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
