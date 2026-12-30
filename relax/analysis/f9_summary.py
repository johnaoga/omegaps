#!/usr/bin/env python3
"""F9 summary: BoolXAI against our circuits.

  python relax/analysis/f9_summary.py --results results/f9 --f7 results/f7 --f8 results/f8 --out reports/summary
cv : test accuracy and literals on the 37 F7 datasets, against F7's tuned circuits (same outer and inner folds).
lim: BoolXAI under literal limits L in {7, 15, 31}, against F7's trees under the same limits.
opt: training errors after 150 s on the 13 CP4IM sets, against F8's alpha part (cl, k = 5) and its real
     part (cl itemsets, hybrid), median over the 10 seeds per dataset.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from xstats import versus  # noqa: E402


def load(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--f7", required=True)
    ap.add_argument("--f8", required=True)
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = ["# F9: BoolXAI (Rosenberg et al. 2023) as a baseline", "",
          "BoolXAI: one formula over items and negated items with And, Or, AtLeast, AtMost, Choose, by simulated "
          "annealing; accuracy as metric, wall-clock budgets (see relax/f9_boolxai.py).", ""]
    # ------------------------------------------------------------------ cv
    B = pd.DataFrame(load(os.path.join(a.results, "cv")))
    if len(B):
        rows = [dict(dataset=r["dataset"], fold=r["fold"], method=r["family"] + "-cv", test_acc=r["cv"]["test_acc"],
                     literals=r["cv"]["n_literals"]) for r in load(os.path.join(a.f7, "circ"))]
        rows += [dict(dataset=r.dataset, fold=r.fold, method="boolxai", test_acc=r.test_acc, literals=r.literals)
                 for r in B.itertuples()]
        R = pd.DataFrame(rows)
        keep = R[R.method == "boolxai"][["dataset", "fold"]]
        R = R.merge(keep, on=["dataset", "fold"])  # folds BoolXAI has finished
        A = R.pivot_table(index="dataset", columns="method", values="test_acc", aggfunc="mean")
        L = R.pivot_table(index="dataset", columns="method", values="literals", aggfunc="mean")
        md += [f"## Test accuracy, F7 protocol ({len(B)} of 370 jobs, {B.dataset.nunique()} datasets)", "",
               "BoolXAI tuned over max_complexity ∈ {5, 8, 12, 20, 30, 50} × regularization ∈ {1e-4, 1e-3, 1e-2} "
               "by the same 5-fold inner CV; ours: k ∈ {1, 2, 3, 5, 8, 10} × λ ∈ {0, 0.5, 1, 2}.", "",
               pd.DataFrame({"test_acc %": A.mean() * 100, "literals (mean)": L.mean(),
                             "literals (median)": L.median()}).round(2).to_markdown(), ""]
        for ours in [m for m in ("cl_a-cv", "rl_a-cv", "cl-cv", "rl-cv") if m in A]:
            W = versus(A, ours, ["boolxai"])
            md += [f"{ours} against BoolXAI:", "", W.round(3).to_markdown(index=False), ""]
        T = pd.concat({"acc": (A * 100).round(1), "literals": L.round(1)}, axis=1)
        md += ["Per dataset:", "", T.to_markdown(), ""]
        B.drop(columns=["grid"]).to_csv(os.path.join(a.out, "f9_cv.csv"), index=False)
    # ------------------------------------------------------------------ lim
    Bl = load(os.path.join(a.results, "lim"))
    if Bl:
        rows = []
        for r in load(os.path.join(a.f7, "trees")):
            for L, fams in r["limits"].items():
                for fam, v in fams.items():
                    rows.append(dict(dataset=r["dataset"], fold=r["fold"], L=int(L), method="tree-" + fam,
                                     test_acc=v["test_acc"], literals=v["n_literals"]))
        for r in Bl:
            for L, v in r["limits"].items():
                rows.append(dict(dataset=r["dataset"], fold=r["fold"], L=int(L), method="boolxai",
                                 test_acc=v["test_acc"], literals=v["n_literals"]))
        R = pd.DataFrame(rows)
        R = R.merge(R[R.method == "boolxai"][["dataset", "fold"]].drop_duplicates(), on=["dataset", "fold"])
        md += [f"## Under the F7 trees' shared literal limits ({len(Bl)} of 370 jobs, {R.dataset.nunique()} datasets)", "",
               "BoolXAI with a literal cap l ∈ {3, 5, 7, 10, 15, 20, 31} × regularization ∈ {1e-4, 1e-3, 1e-2}, "
               "l ≤ L, chosen by the same inner CV; trees: F7 (DL8.5, (2^d − 1)·s ≤ L). Test accuracy in %, "
               "literals = literals of the returned model (mean over datasets).", ""]
        tab, tests = [], []
        for L in sorted(R.L.unique()):
            q = R[R.L == L]
            A = q.pivot_table(index="dataset", columns="method", values="test_acc", aggfunc="mean")
            Lt = q.pivot_table(index="dataset", columns="method", values="literals", aggfunc="mean")
            for m in A:
                tab.append(dict(L=L, method=m, test_acc=round(A[m].mean() * 100, 2), literals=round(Lt[m].mean(), 2)))
            W = versus(A, "boolxai", [m for m in A if m != "boolxai"])
            W.insert(0, "L", L)
            tests.append(W)
        md += [pd.DataFrame(tab).to_markdown(index=False), "", "BoolXAI against each tree family "
               "(mean_diff > 0: BoolXAI better):", "", pd.concat(tests).round(3).to_markdown(index=False), ""]
        P = R.pivot_table(index="dataset", columns=["L", "method"], values="test_acc", aggfunc="mean") * 100
        md += ["Per dataset (test accuracy %):", "", P.round(1).to_markdown(), ""]
        pd.DataFrame([dict(dataset=r["dataset"], fold=r["fold"], L=int(L), **{k: v for k, v in d.items()})
                      for r in Bl for L, d in r["limits"].items()]).to_csv(os.path.join(a.out, "f9_lim.csv"), index=False)
    # ------------------------------------------------------------------ opt
    O = pd.DataFrame(load(os.path.join(a.results, "opt")))
    if len(O):
        rows = [dict(dataset=r.dataset, seed=r.seed, method="boolxai-" + r.lang + (f"-{r.budget:.0f}s" if getattr(r, "budget", 0) == getattr(r, "budget", 1) else ""), train_err=r.train_err,
                     literals=r.literals) for r in O.itertuples()]
        for part, keep in (("alpha", {"gate-kick": "gates (restarts)", "gate-hybrid": "gates (hybrid)"}),
                           ("real", {"hybrid": "itemsets (hybrid)"})):
            for p in glob.glob(os.path.join(a.f8, part, "*.jsonl")):
                for ln in open(p):
                    r = json.loads(ln)
                    ds, task = r["family"].split()
                    if task == "cl" and r["method"] in keep:
                        rows.append(dict(dataset=ds, seed=r["inst"], method=keep[r["method"]],
                                         train_err=r["best_err"], literals=r.get("literals")))
        R = pd.DataFrame(rows)
        M = R.pivot_table(index="dataset", columns="method", values="train_err", aggfunc="median")
        md += [f"## Training errors after 150 s, CL, 13 CP4IM sets ({len(O)} of 299 BoolXAI runs)", "",
               "Median over 10 seeds. Ours: k = 5 (F8). BoolXAI: no complexity cap, regularization 0; "
               "native = all operators, depth 3; gates = Or/And/AtLeast, depth 2 (contains every CL gate circuit); "
               "native-1500s = native at 10x the time, seeds 0-2.",
               "", M.to_markdown(), ""]
        for ours in [m for m in ("gates (hybrid)", "gates (restarts)", "itemsets (hybrid)") if m in M]:
            for b in [c for c in M if c.startswith("boolxai")]:
                s = M[[ours, b]].dropna()
                w, t, l_ = (s[ours] < s[b]).sum(), (s[ours] == s[b]).sum(), (s[ours] > s[b]).sum()
                p = binomtest(int(w), int(w + l_)).pvalue if w + l_ else 1.0
                md.append(f"- {ours} against {b}: {w} better, {t} equal, {l_} worse (sign test p = {p:.2g}).")
        md.append("")
        S = R[R.method.str.startswith("boolxai")].groupby("method").literals.median()
        md += ["Median literals of the BoolXAI formulas: " + ", ".join(f"{k} {v:g}" for k, v in S.items()), ""]
        O.to_csv(os.path.join(a.out, "f9_opt.csv"), index=False)
    open(os.path.join(a.out, "F9.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
