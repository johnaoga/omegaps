#!/usr/bin/env python3
"""X3 summary: MIP solvers from a fair start (results/x3): constant and greedy columns, HiGHS and
Gurobi warm-started from greedy, Gurobi cold and warm on the E9 sizes, wall and CPU time.

  python relax/analysis/x3_summary.py --results results/x3 --x2 reports/summary/x2_runs.csv \
      --x1 reports/summary/x1_runs.csv --e13 reports/summary/e13_ils.csv --out reports/summary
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

from xstats import table  # noqa: E402


def load_json(p):
    try:
        return json.load(open(p))
    except (OSError, json.JSONDecodeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/x3")
    ap.add_argument("--x2", default="reports/summary/x2_runs.csv")
    ap.add_argument("--x1", default="reports/summary/x1_runs.csv")
    ap.add_argument("--e13", default="reports/summary/e13_ils.csv")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    B = pd.DataFrame([json.loads(ln) for ln in open(os.path.join(a.results, "baselines.jsonl"))])
    rows = []
    for _, c in B.iterrows():
        r = dict(part=c.part, tag=c.tag, dataset=c.dataset, task=c.task, soft=c.soft, n=c.n, constant=c.constant,
                 greedy=c.greedy, greedy_s=c.greedy_s, N=c.get("N"), seed=c.get("seed"))
        h = load_json(os.path.join(a.results, "highs", c.tag + "_w.json"))
        if h:
            gap = h.get("mip_gap")
            r.update(highs_w=h.get("error"), highs_opt=h.get("proved_optimal"), highs_wall=h.get("wall_s"),
                     highs_cpu=h.get("cpu_s"),
                     highs_bound=(h["error"] * (1 - gap) if gap is not None and h.get("error") is not None else None))
        for mode in ("w", "c"):
            g = load_json(os.path.join(a.results, "grb", f"{c.tag}_{mode}.json"))
            if g and "obj" in g:
                bd = g.get("bound")
                # errors are >= 0: a negative or infinite bound is Gurobi's root bound before any LP solve (no information)
                bd = max(float(bd), 0.0) if bd is not None and np.isfinite(bd) else (0.0 if bd is not None else None)
                r.update({f"grb_{mode}": g.get("obj"), f"grb_{mode}_bound": bd,
                          f"grb_{mode}_opt": g.get("status_name") == "optimal" or g.get("gap") == 0,
                          f"grb_{mode}_wall": g.get("wall_s"), f"grb_{mode}_cpu": g.get("cpu_s")})
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "x3_runs.csv"), index=False)
    md = ["# X3: the MIP comparison from a fair start", ""]

    # ---------------- part A
    A = R[R.part == "A"].copy()
    A["circuit"] = A.task + np.where(A.soft, "-α", "")
    best = {}
    if os.path.exists(a.e13):
        E = pd.read_csv(a.e13)
        for _, e in E.iterrows():
            circ = e.circuit.replace("-soft", "-α")
            cols = [c for c in ("grad_ils", "random_ils") if c in E]
            best[(e.dataset, circ)] = e[cols].min()
    if os.path.exists(a.x2):
        X2 = pd.read_csv(a.x2)
        for (ds, circ), v in X2.groupby(["dataset", "circuit"])["best_err"].min().items():
            best[(ds, circ)] = min(best.get((ds, circ), v), v)
    A["ls_best"] = [best.get((r.dataset, r.circuit)) for r in A.itertuples()]
    A["ls_best"] = A.ls_best.astype(float).round(6)
    for c in ("highs_w", "grb_w", "grb_c"):
        if c in A:
            A[c] = A[c].astype(float).round(6)  # MIP objectives carry float noise (38.9999999)
    md += ["## Part A: the 65 circuits, MIPs warm-started from greedy", "",
           "constant: majority class; greedy: omegaps greedy; highs_w: HiGHS from greedy (1 h, 4 threads); grb_w: "
           "Gurobi from greedy (20 min, 16 threads); ls_best: best local-search error (E13 ILS and X2; PDT depth 2 everywhere).", ""]
    cols = ["tag", "n", "constant", "greedy", "highs_w", "highs_opt", "grb_w", "grb_w_bound", "grb_w_opt", "ls_best",
            "greedy_s", "highs_wall", "highs_cpu", "grb_w_wall", "grb_w_cpu"]
    md += [table(A[[c for c in cols if c in A]], ".1f"), ""]
    summ = []
    for solver in ("highs_w", "grb_w"):
        if solver not in A:
            continue
        s = A.dropna(subset=[solver])
        summ.append(dict(solver=solver, runs=len(s), improved_greedy=int((s[solver] < s.greedy).sum()),
                         equal_greedy=int((s[solver] == s.greedy).sum()),
                         reach_ls_best=int((s[solver] <= s.ls_best).sum()), worse_than_ls=int((s[solver] > s.ls_best).sum()),
                         below_ls_best=int((s[solver] < s.ls_best).sum()),
                         proved=int(s[solver.replace("_w", "_opt") if solver == "highs_w" else "grb_w_opt"].fillna(False).sum())))
    md += ["Summary:", "", table(pd.DataFrame(summ), ".0f"), ""]
    if "grb_w_bound" in A:
        nb = A.dropna(subset=["grb_w_bound"])
        md += [f"Gurobi from greedy: final bound ≥ 1 on {int((nb.grb_w_bound >= 1 - 1e-9).sum())} of {len(nb)} circuits.", ""]

    # ---------------- part B
    Bp = R[R.part == "B"].copy()
    if len(Bp):
        Bp["N"] = Bp.N.astype(int)
        ls = None
        if os.path.exists(a.x1):
            X1 = pd.read_csv(a.x1)
            X1 = X1[(X1.family == "indep") & (X1.method == "rand_ls") & (X1.seed < 3)]
            ls = X1.assign(N=X1.n.astype(int)).groupby(["N", "task"])[["err_B", "B"]].median()
        agg = {"greedy": "median", "greedy_s": "median"}
        for c in ("highs_w", "highs_wall", "highs_cpu", "grb_c", "grb_c_bound", "grb_c_wall", "grb_c_cpu", "grb_w",
                  "grb_w_bound", "grb_w_wall", "grb_w_cpu"):
            if c in Bp:
                agg[c] = "median"
        G = Bp.groupby(["N", "task"]).agg(agg)
        for c in ("greedy", "highs_w", "grb_c", "grb_w", "grb_c_bound", "grb_w_bound"):
            if c in G:
                G[c + " %"] = 100 * G[c] / G.index.get_level_values("N")
        if ls is not None:
            G = G.join(ls.rename(columns={"err_B": "ls % @B", "B": "ls B s"}))
        show = [c for c in ("greedy %", "greedy_s", "highs_w %", "highs_wall", "highs_cpu", "grb_c %", "grb_c_bound %",
                            "grb_c_wall", "grb_c_cpu", "grb_w %", "grb_w_bound %", "grb_w_wall", "grb_w_cpu", "ls % @B",
                            "ls B s") if c in G]
        md += ["## Part B: E9 data (m = 50, planted 5-term DNF, 5 % noise), medians over seeds 0–2", "",
               "Errors in % of rows. HiGHS: warm from greedy, 600 s, 1 thread, N ≤ 1e5. Gurobi: cold and warm from greedy, "
               "600 s, 1 thread, model building included (hard stop 2 h), 96 GB; bounds clipped at 0. ls: X1 random "
               "start + local search at its budget B (same generator; X1 seeds 0–2).", "", table(G[show].reset_index(), ".2f"), ""]
        # runs that returned nothing
        miss = []
        for c in Bp.itertuples():
            for mode in ("c", "w"):
                if getattr(c, f"grb_{mode}", None) is None or pd.isna(getattr(c, f"grb_{mode}", None)):
                    miss.append(f"grb_{mode} N={c.N} {c.task} s{c.tag.rsplit('_s', 1)[-1]}")
            if c.N <= 100000 and (getattr(c, "highs_w", None) is None or pd.isna(getattr(c, "highs_w", None))):
                miss.append(f"highs_w N={c.N} {c.task} s{c.tag.rsplit('_s', 1)[-1]}")
        if miss:
            md += [f"No result ({len(miss)} runs): " + "; ".join(miss) + ". Gurobi at N = 10⁶: every run was killed "
                   "for memory (96 GB) during presolve, after 65–79 min, before a first solution. HiGHS at N = 10⁵: "
                   "killed at the 6 h Slurm limit, its 600 s time limit not honoured (the one run that returned took "
                   "21,242 s).", ""]
    open(os.path.join(a.out, "X3.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
