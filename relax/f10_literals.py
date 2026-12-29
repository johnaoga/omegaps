#!/usr/bin/env python3
"""F10: BoolXAI against our search under the same total limit on literals.

Training errors on the 13 CP4IM sets (full data, concept learning, the one task BoolXAI covers), for a total
limit L in {5, 10, 15, 20, 30, 50} literals, 10 seeds, 150 s per method (the X2 budget), one core each.
  gates     : our CL alpha-gate circuit, k = 5, gate restarts (F1), --max-total L
  itemsets  : our CL itemset circuit (k-term DNF), k = 5, the F5 portfolio (--hybrid), --max-total L
  bx-native : BoolXAI, all operators, depth 3, at most L literals (F9's literal cap), regularization 0
  bx-gates  : BoolXAI, Or / And / AtLeast, depth 2 (contains every CL gate circuit), at most L literals
Our limit counts the items of every pattern, also of CL patterns switched off, so it is never looser than
BoolXAI's (which counts the literals in its formula). Every result is checked against its limit.
One job = (dataset, L, seed), the four methods in turn: 13 x 6 x 10 = 780 jobs, about 10 min each.

  python relax/f10_literals.py run --index 0
  python relax/f10_literals.py summary --out results/f10
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
LIMITS = (5, 10, 15, 20, 30, 50)
SEEDS = range(10)
METHODS = ("gates", "itemsets", "bx-native", "bx-gates")
K = 5


def jobs():
    return [dict(dataset=d, L=L, seed=s) for d in CP4IM for L in LIMITS for s in SEEDS]


def run_method(name, path, L, seed, budget):
    if name in ("gates", "itemsets"):
        soft = name == "gates"
        r = LS.run_ls(path, "cl", k=K, soft=soft, moves="full", start="random", budget=budget, seed=seed,
                      gate_kick=soft, extra_args=("--max-total", str(L)) + (() if soft else ("--hybrid",)))
        lits = sum(len(v) for v in r["model"]["items"])
        assert lits <= L, (name, lits, L)
        return dict(train_err=r["best_err"], literals=lits, best_s=r["best_s"], total_s=r["total_s"])
    import f9_boolxai as F9
    X, y = D.load_source(path)
    r = F9.fit(X, y, budget, seed, None, 0.0, lang=name[3:], max_literals=L)
    assert r["literals"] <= L and F9.errors(r["rule"], X, y) == r["train_err"]
    return dict(train_err=r["train_err"], literals=r["literals"], complexity=r["complexity"], depth=r["depth"],
                iters_per_start=r["iters_per_start"], total_s=r["elapsed_s"], rule=str(r["rule"]))


def run(a):
    J = jobs()
    for i in a.index:
        j = J[i]
        out = os.path.join(a.out, "runs", f"{i}.jsonl")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        done = {json.loads(ln)["method"] for ln in open(out)} if os.path.exists(out) else set()
        path = os.path.join(a.data_dir, j["dataset"] + ".dat")
        for m in METHODS:
            if m in done:
                continue
            row = dict(j, job=i, method=m, budget=a.budget, **run_method(m, path, j["L"], j["seed"], a.budget))
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "rule"}), flush=True)


def summary(a):
    import pandas as pd
    from scipy.stats import binomtest, wilcoxon

    d = pd.DataFrame([json.loads(ln) for p in glob.glob(os.path.join(a.out, "runs", "*.jsonl")) for ln in open(p)])
    os.makedirs(a.summary_dir, exist_ok=True)
    d.drop(columns=["rule"], errors="ignore").to_csv(os.path.join(a.summary_dir, "f10_runs.csv"), index=False)
    M = d.pivot_table(index=["L", "dataset"], columns="method", values="train_err", aggfunc="median")
    Lm = d.pivot_table(index="L", columns="method", values="literals", aggfunc="median")
    md = ["# F10: BoolXAI against our search under the same total limit on literals", "",
          f"{d.job.nunique()} of {len(jobs())} jobs. Training errors, 13 CP4IM sets, CL, 150 s, one core; "
          "median over 10 seeds. Ours: k = 5; the limit counts every pattern's items.", "",
          "Median literals used:", "", Lm.to_markdown(), "", "## Ours against BoolXAI, per limit (datasets)", ""]
    rows = []
    for L, q in M.groupby(level="L"):
        for ours in ("gates", "itemsets"):
            for b in ("bx-native", "bx-gates"):
                s = q[[ours, b]].dropna()
                w, t, l_ = int((s[ours] < s[b]).sum()), int((s[ours] == s[b]).sum()), int((s[ours] > s[b]).sum())
                rows.append(dict(L=L, ours=ours, baseline=b, better=w, equal=t, worse=l_,
                                 sign_p=binomtest(w, w + l_).pvalue if w + l_ else 1.0,
                                 median_err_ours=s[ours].median(), median_err_bx=s[b].median()))
    md += [pd.DataFrame(rows).round(4).to_markdown(index=False), ""]
    # per seed, pooled over datasets and limits
    P = d.pivot_table(index=["dataset", "L", "seed"], columns="method", values="train_err")
    md += ["## Per run (dataset, limit, seed), pooled", ""]
    for ours in ("gates", "itemsets"):
        for b in ("bx-native", "bx-gates"):
            s = P[[ours, b]].dropna()
            dd = s[ours] - s[b]
            p = wilcoxon(dd[dd != 0]).pvalue if (dd != 0).sum() else 1.0
            md.append(f"- {ours} against {b}: {(dd < 0).sum()} better, {(dd == 0).sum()} equal, {(dd > 0).sum()} "
                      f"worse of {len(dd)} (Wilcoxon p = {p:.2g}).")
    md += ["", "## Median training errors per dataset and limit", ""]
    W = M.unstack("L")
    for m in METHODS:
        if m in W.columns.get_level_values(0):
            md += [f"{m}:", "", W[m].to_markdown(), ""]
    open(os.path.join(a.summary_dir, "F10.md"), "w").write("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["run", "summary", "list"])
    ap.add_argument("--index", type=int, nargs="*", default=[])
    ap.add_argument("--budget", type=float, default=150.0)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--out", default="results/f10")
    ap.add_argument("--summary-dir", default="reports/summary")
    a = ap.parse_args()
    if a.part == "list":
        print(len(jobs()))
    elif a.part == "run":
        run(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
