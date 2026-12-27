#!/usr/bin/env python3
"""X9 summary: column-generation LP lower bounds for K-term DNFs under 0-1 loss (results/x9/*.json),
against the best known training errors (k = 5: reports/summary/e13_ils.csv, X2 if given) and the
Gurobi bounds of E2/E3 (reports/summary/bounds_cert.csv).

  python relax/analysis/x9_summary.py --results results/x9 --e13 reports/summary/e13_ils.csv \
      --x2 reports/summary/x2_runs.csv --out reports/summary
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

from xstats import table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/x9")
    ap.add_argument("--e13", default="reports/summary/e13_ils.csv")
    ap.add_argument("--e2", default="reports/summary/e2_gradient_vs_mip.csv")
    ap.add_argument("--e3", default="reports/summary/e3_warm_start.csv")
    ap.add_argument("--x2", default="reports/summary/x2_runs.csv")
    ap.add_argument("--x4", default="results/x4")
    ap.add_argument("--ub", default="reports/summary/x9_ls_ub.csv",
                    help="local-search upper bounds at every K (validity check: LB <= UB)")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    rows = []
    for f in glob.glob(os.path.join(a.results, "*.json")):
        d = json.load(open(f))
        rows.append(dict(dataset=d["dataset"], K=d["K"], variant="disagg" if d.get("disagg") else "agg", N=d["N"],
                         lb=d["lb"], lb_int=d["lb_int"], lp=d["lp"], converged=d["converged"], iters=d["iters"],
                         cols=d["cols"], secs=d["secs"]))
    R = pd.DataFrame(rows)
    W = R.pivot_table(index=["dataset", "K", "N"], columns="variant", values=["lb_int", "converged", "secs"],
                      aggfunc="first")
    W.columns = [f"{b}_{a_}" for a_, b in W.columns]
    W = W.reset_index()
    best = {}
    if os.path.exists(a.e13):
        E = pd.read_csv(a.e13)
        E = E[E.circuit == "cl"]
        cols = [c for c in ("grad_ils", "random_ils", "mip_best") if c in E]
        for _, r in E.iterrows():
            best[(r.dataset, 5)] = r[cols].min()
    if os.path.exists(a.x2):
        X2 = pd.read_csv(a.x2)
        X2 = X2[(X2.task == "cl") & (~X2.soft)]
        for ds, v in X2.groupby("dataset")["best_err"].min().items():
            best[(ds, 5)] = min(best.get((ds, 5), v), v)
    if os.path.isdir(a.x4):  # X4 trains on 90 % folds: not comparable; only k = 5 full-data numbers are used
        pass
    W["best_known"] = [best.get((r.dataset, r.K)) for r in W.itertuples()]
    gb = {}
    for path, cols in ((a.e2, ["gurobi_bound"]), (a.e3, ["grb_cold_bound", "grb_warm_bound"])):
        if os.path.exists(path):
            E = pd.read_csv(path)
            E = E[E.circuit == "cl"]
            for _, r in E.iterrows():
                v = pd.to_numeric(r[[c for c in cols if c in E]], errors="coerce").max()
                if pd.notna(v):
                    gb[r.dataset] = max(gb.get(r.dataset, 0.0), float(v))
    W["gurobi_bound_k5"] = [gb.get(r.dataset) if r.K == 5 else None for r in W.itertuples()]
    if os.path.exists(a.ub):
        U = pd.read_csv(a.ub).set_index(["dataset", "K"]).ls_ub
        W["ls_ub"] = [U.get((r.dataset, r.K)) for r in W.itertuples()]
        W["best_known"] = W[["best_known", "ls_ub"]].min(axis=1)
    if "disagg_lb_int" in W and "best_known" in W:
        W["closed_gap_%"] = 100 * W["disagg_lb_int"] / W["best_known"].where(W["best_known"] > 0)
    R.to_csv(os.path.join(a.out, "x9_bounds.csv"), index=False)
    md = ["# X9: a column-generation LP lower bound for K-term DNFs under 0-1 loss", "",
          "LP over all conjunctions (columns priced exactly by branch and bound), rows merged into duplicates; "
          "positives must be covered (ξ_i + Σ_k∋i w_k ≥ 1), negatives pay ζ_i ≥ (1/K) Σ_k∋i w_k (agg) or also "
          "ζ_i ≥ w_k for every generated k (disagg, stronger); Σ w_k ≤ K. Dash et al.'s Hamming charge overcounts "
          "the 0-1 error and is not a lower bound. Every reported bound is valid: the Lagrangian (Farley) bound "
          "during the run, the LP value when column generation converged. lb_int = ⌈LB⌉ (errors are integers). "
          "The compact MIP's LP bound is 0 for every K ≥ 2 (Prop. 2).", "",
          table(W, ".1f"), ""]
    lbc = [c for c in ("agg_lb_int", "disagg_lb_int") if c in W]
    if "best_known" in W and lbc:
        bad = W[(W[lbc].max(axis=1) > W.best_known + 1e-9)]
        md += [f"Validity check (every bound ≤ the best model known at that K, from E13 / X2 at K = 5 and "
               f"2 × 10 s of local search at every K): {len(bad)} violations.", ""]
    if "disagg_lb_int" in W:
        k5 = W[W.K == 5]
        pos = int((k5["disagg_lb_int"] > 0).sum())
        md += [f"K = 5: non-zero bound on {pos} of {len(k5)} datasets (disagg)."]
        if "gurobi_bound_k5" in W:
            better = int((k5["disagg_lb_int"] > k5["gurobi_bound_k5"].fillna(0) + 1e-9).sum())
            md += [f"Above the best global Gurobi bound of E2/E3 (20-min and warm/cold runs) on {better} of {len(k5)}."]
        md += [""]
    open(os.path.join(a.out, "X9.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
