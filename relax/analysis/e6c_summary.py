#!/usr/bin/env python3
"""Summary of E6c (results/e6c/*.jsonl): test/train accuracy per dataset and config, tree sizes, and paired
Wilcoxon tests of `grad` against each control, over the 13 dataset means and over all folds.

Usage: python relax/analysis/e6c_summary.py results/e6c reports/summary
Writes E6C.md and e6c_folds.csv into the second folder.
"""
import glob
import json
import os
import sys

import pandas as pd
from scipy.stats import wilcoxon

src, dst = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(src, "*.jsonl"))):
    if f.endswith("_sets.jsonl"):
        continue
    for line in open(f):
        r = json.loads(line)
        r.pop("tree", None)
        r.pop("sets", None)
        rows.append(r)
A = pd.DataFrame(rows)


def md(df):
    try:
        return df.to_markdown()
    except ImportError:  # no tabulate in the venv
        return "```\n" + df.to_string() + "\n```"


os.makedirs(dst, exist_ok=True)
A.to_csv(os.path.join(dst, "e6c_folds.csv"), index=False)
ok = A[A.get("error").isna()] if "error" in A else A
order = ["items", "grad", "ig3-topG", "ig10-topG", "random-G", "mined3-all"]
te = ok.pivot_table(index="dataset", columns="config", values="test_acc").reindex(columns=order) * 100
tr = ok.pivot_table(index="dataset", columns="config", values="train_acc").reindex(columns=order) * 100
lit = ok.pivot_table(index="dataset", columns="config", values="n_literals").reindex(columns=order)
out = ["## E6c — what the hybrid trees owe to the gradient itemsets", "",
       "DL8.5 depth 3 over the items plus: grad = E6b gradient itemsets (|G| per fold); ig3/ig10-topG = the |G| "
       "mined 2-3 itemsets with the highest information gain at support >= 3 % / 10 %; random-G = |G| random "
       "itemsets of the same sizes; mined3-all = all mined itemsets (10 %, top 2000).", "",
       "Test accuracy (%)", "", md(te.round(1)), "", "Mean: " + ", ".join(f"{c} {te[c].mean():.2f}" for c in order), "",
       "Train accuracy (%)", "", md(tr.round(1)), "", "Literals in node tests (mean)", "", md(lit.round(1)), ""]
fold = ok.pivot_table(index=["dataset", "fold"], columns="config", values="test_acc")
def pval(d):
    d = d.dropna()
    try:
        return wilcoxon(d).pvalue if (d != 0).any() else float("nan")
    except ValueError:
        return float("nan")


for c in order[2:] + ["items"]:
    if c not in fold or "grad" not in fold:
        continue
    d1 = (te["grad"] - te[c]).dropna()
    d2 = (fold["grad"] - fold[c]).dropna()
    p1, p2 = pval(d1), pval(d2)
    out.append(f"- grad vs {c}: {d1.mean():+.2f} points over datasets (wins {int((d1 > 0).sum())}, losses "
               f"{int((d1 < 0).sum())}, Wilcoxon p = {p1:.3f}); over {len(d2)} folds p = {p2:.3f}")
if "timeout" in ok:
    out += ["", f"DL8.5 timeouts: {int(ok.timeout.fillna(False).sum())} runs "
            f"({ok[ok.timeout.fillna(False)].groupby('config').size().to_dict()})"]
if "error" in A:
    out += [f"Errors: {int(A.error.notna().sum())} runs"]
open(os.path.join(dst, "E6C.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
