#!/usr/bin/env python3
"""X6 summary: E14 (alpha-gates in CL / RL) and E6d (learned tests for optimal trees) on the 13 CP4IM
sets plus the 24 OpenML sets of data/x6, with dataset-level tests: Wilcoxon signed-rank and the
Bayesian signed-rank test with a region of practical equivalence of 1 accuracy point.

  python relax/analysis/x6_summary.py --results results --out reports/summary
     reads results/e14, results/e6c, results/e6d (CP4IM) and results/x6/{e14,e6c,e6d} (new sets)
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

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]


def jl(pattern, skip=("_sets", "_circ")):
    rows = []
    for f in sorted(glob.glob(pattern)):
        if any(s in os.path.basename(f) for s in skip):
            continue
        for ln in open(f):
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            for k in ("tree", "sets", "trace", "fringe_new_per_round"):
                r.pop(k, None)
            rows.append(r)
    return pd.DataFrame(rows)


def e14(R):
    rows = []
    for src, pat in (("cp4im", os.path.join(R, "e14", "*.jsonl")), ("x6", os.path.join(R, "x6", "e14", "*.jsonl"))):
        D = jl(pat)
        for _, r in D.iterrows():
            for v in ("hard", "soft", "soft_from_hard"):
                if isinstance(r.get(v), dict) and "test_err" in r[v]:
                    rows.append(dict(source=src, dataset=r["dataset"], task=r["task"], seed=r["seed"], fold=r["fold"],
                                     variant=v, test_acc=1 - r[v]["test_err"], train_acc=1 - r[v]["train_err"],
                                     literals=r[v]["size"]["n_literals"]))
    return pd.DataFrame(rows)


def e6(R):
    parts = []
    for src, base in (("cp4im", R), ("x6", os.path.join(R, "x6"))):
        A = jl(os.path.join(base, "e6d", "*_g2.jsonl"))
        B = jl(os.path.join(base, "e6c", "*.jsonl"))
        if len(B):
            B = B[B.config.isin(["items", "grad", "ig3-topG"])].copy()
            B["config"] = B.config.map({"items": "items-d3", "grad": "grad-d3", "ig3-topG": "ig3-topG-d3"})
        D = pd.concat([A, B], ignore_index=True)
        if len(D):
            if "error" in D:
                D = D[D["error"].isna()]
            D["source"] = src
            parts.append(D[["source", "dataset", "fold", "config", "test_acc", "n_literals"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    md = ["# X6: more datasets for E14 and E6d (dataset-level tests)", "",
          "13 CP4IM sets + 24 OpenML sets (data/x6, relax/x6_data.py; binarised like CP4IM). Tests over datasets: "
          "Wilcoxon signed-rank and the Bayesian signed-rank test (Benavoli et al. 2017) with a ROPE of ±1 accuracy point "
          "(P_worse / P_rope / P_better: posterior probability that the first method is worse by more than 1 point, "
          "equivalent, better by more than 1 point).", ""]
    E = e14(a.results)
    if len(E):
        E.to_csv(os.path.join(a.out, "x6_e14_runs.csv"), index=False)
        ds_count = E.groupby("source")["dataset"].nunique().to_dict()
        md += ["## E14: α-gates against itemsets (CL and RL, 5 seeds × 10 folds)", "",
               f"Datasets: {ds_count}.", ""]
        for task in ("cl", "rl"):
            S = E[E.task == task]
            acc = S.pivot_table(index="dataset", columns="variant", values="test_acc", aggfunc="mean")
            lit = S.pivot_table(index="dataset", columns="variant", values="literals", aggfunc="mean")
            full = acc.dropna()
            for sub, idx in (("all", full.index), ("cp4im", [d for d in full.index if d in CP4IM]),
                             ("new", [d for d in full.index if d not in CP4IM])):
                W = pd.concat([versus(full.loc[idx], "soft_from_hard", ["hard"]), versus(full.loc[idx], "soft", ["hard"])])
                W.insert(0, "datasets", sub)
                W["lits_ours"] = [lit.loc[idx, "soft_from_hard"].mean(), lit.loc[idx, "soft"].mean()]
                W["lits_hard"] = lit.loc[idx, "hard"].mean()
                md += [f"### {task}: {sub} ({len(idx)} datasets)", "", table(W, ".3f"), ""]
            T = (100 * full).round(2)
            T["Δ soft_from_hard"] = T["soft_from_hard"] - T["hard"]
            md += [f"Per-dataset mean test accuracy ({task}):", "", table(T.reset_index(), ".2f"), ""]
    F = e6(a.results)
    if len(F):
        F.to_csv(os.path.join(a.out, "x6_e6d_folds.csv"), index=False)
        acc = F.pivot_table(index="dataset", columns="config", values="test_acc", aggfunc="mean")
        lit = F.pivot_table(index="dataset", columns="config", values="n_literals", aggfunc="mean")
        cfgs = [c for c in ("items-d3", "grad-d3", "ig3-topG-d3", "mofn-d3", "grad-mofn-d3") if c in acc]
        full = acc[cfgs].dropna()
        md += ["## E6d: learned tests for optimal depth-3 trees (DL8.5), 10 folds", "",
               f"{len(full)} datasets with every configuration ({sum(d in CP4IM for d in full.index)} CP4IM).", "",
               table(pd.DataFrame(dict(config=cfgs, test_acc=[100 * full[c].mean() for c in cfgs],
                                       literals=[lit.loc[full.index, c].mean() for c in cfgs])), ".2f"), ""]
        for sub, idx in (("all", full.index), ("cp4im", [d for d in full.index if d in CP4IM]),
                         ("new", [d for d in full.index if d not in CP4IM])):
            rows = [versus(full.loc[idx], o, ["items-d3"]) for o in ("grad-mofn-d3", "mofn-d3", "grad-d3")
                    if o in full]
            rows += [versus(full.loc[idx], "grad-mofn-d3", ["grad-d3"])] if "grad-d3" in full else []
            W = pd.concat(rows)
            W.insert(0, "datasets", sub)
            md += [f"### {sub} ({len(idx)} datasets)", "", table(W, ".3f"), ""]
        md += ["Per-dataset mean test accuracy:", "", table((100 * full).round(2).reset_index(), ".2f"), ""]
    open(os.path.join(a.out, "X6.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
