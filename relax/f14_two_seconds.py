#!/usr/bin/env python3
"""F14: our error after 2 s, the time BRCG (Dash et al., 2018) takes in the median.

BRCG stops by itself (column generation converges): median 2.2 s per (dataset, L) cell in F12, 1.1-150 s in
all. Our search runs its whole budget (150 s in F10/F12). Here every arm of ours that F12 compared with BRCG
is rerun with a budget of 2 s, and with BRCG's own time in that cell (its measured total_s, rounded up to
0.1 s), on the same cells and seeds:
  gates     CL m-of-n gates, k = 5, soft, gate restarts, --max-total L               (F10 "gates")
  itemsets  CL itemsets, k = 5, F5 portfolio (--hybrid), --max-total L              (F10 "itemsets")
  kbest     CL itemsets, k in {2, 3, 5, 8, 10} (k <= L), the budget split equally,
            best training error kept, --hybrid --max-total L                         (F12 "itemsets-kbest")
F13's empty start (k = L, ILS) needs no rerun: its traces give its error at 2 s and at BRCG's time.
Our budget counts from the start of the search, after the data are loaded (a few ms on CP4IM);
BRCG's time includes its own setup.

  13 CP4IM x L in {5, 10, 15, 20, 30, 50} x seeds 0-9 = 780 jobs; per job 3 arms x 2 budgets.

  python relax/f14_two_seconds.py run --index 0 --f12 results/f12
  python relax/f14_two_seconds.py summary --f10 results/f10 --f12 results/f12 --f13 results/f13
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
LIMITS = (5, 10, 15, 20, 30, 50)
KS = (2, 3, 5, 8, 10)
ARMS = ("gates", "itemsets", "kbest")


def jobs():
    return [dict(dataset=d, L=L, seed=s) for d in CP4IM for L in LIMITS for s in range(10)]


def brcg_times(f12):
    out = {}
    for p in glob.glob(os.path.join(f12, "runs", "*.json")):
        r = json.load(open(p))
        out[(r["dataset"], r["L"])] = (r["total_s"], r["train_err"])
    return out


def one(LS, path, arm, L, seed, budget):
    if arm == "kbest":
        ks = [k for k in KS if k <= L]
        per = []
        for k in ks:
            r = LS.run_ls(path, "cl", k=k, soft=False, moves="full", start="random", budget=budget / len(ks),
                          seed=seed, extra_args=("--max-total", str(L), "--hybrid"))
            per.append((r["best_err"], sum(len(v) for v in r["model"]["items"]), k))
        assert all(p[1] <= L for p in per)
        e, lits, k = min(per)
        return dict(train_err=e, literals=lits, best_k=k)
    soft = arm == "gates"
    r = LS.run_ls(path, "cl", k=5, soft=soft, moves="full", start="random", budget=budget, seed=seed,
                  gate_kick=soft, extra_args=("--max-total", str(L)) + (() if soft else ("--hybrid",)))
    lits = sum(len(v) for v in r["model"]["items"])
    assert lits <= L
    return dict(train_err=r["best_err"], literals=lits, best_s=r["best_s"])


def run(a):
    from omegaps_relax import ls as LS

    J, T = jobs(), brcg_times(a.f12)
    od = os.path.join(a.out, "runs")
    os.makedirs(od, exist_ok=True)
    for i in a.index:
        j = J[i]
        out = os.path.join(od, f"{i}.jsonl")
        done = {(q["arm"], q["budget_kind"]) for q in map(json.loads, open(out))} if os.path.exists(out) else set()
        bt = T[(j["dataset"], j["L"])][0]
        path = os.path.join(a.data_dir, j["dataset"] + ".dat")
        for kind, b in (("2s", 2.0), ("brcg", math.ceil(bt * 10) / 10)):
            for arm in ARMS:
                if (arm, kind) in done:
                    continue
                res = dict(j, job=i, arm=arm, budget_kind=kind, budget=b, brcg_s=bt,
                           **one(LS, path, arm, j["L"], j["seed"], b * a.budget_scale))
                with open(out, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print(json.dumps(res), flush=True)


def _sign(w, l_):
    from scipy.stats import binomtest

    return binomtest(w, w + l_, 0.5).pvalue if w + l_ else 1.0


def summary(a):
    import pandas as pd

    E = pd.DataFrame([json.loads(l) for p in glob.glob(os.path.join(a.out, "runs", "*.jsonl")) for l in open(p)])
    T = brcg_times(a.f12)
    B = pd.DataFrame([dict(dataset=d, L=L, brcg=e, brcg_s=s) for (d, L), (s, e) in T.items()]).set_index(["dataset", "L"])
    cells = B.copy()
    for kind in ("2s", "brcg"):
        for arm in ARMS:
            cells[f"{arm}_{kind}"] = E[(E.arm == arm) & (E.budget_kind == kind)].groupby(["dataset", "L"]).train_err.median()
    # the 150 s results these runs repeat at 2 s
    F10 = pd.DataFrame([json.loads(l) for p in glob.glob(os.path.join(a.f10, "runs", "*.jsonl")) for l in open(p)])
    for arm in ("gates", "itemsets"):
        cells[f"{arm}_150s"] = F10[F10.method == arm].groupby(["dataset", "L"]).train_err.median()
    K = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(a.f12, "kbest", "*.json"))])
    cells["kbest_150s"] = K.groupby(["dataset", "L"]).train_err.median()
    F13 = pd.read_csv(a.f13_runs) if a.f13_runs and os.path.exists(a.f13_runs) else None
    if F13 is not None:
        I = F13[F13.arm == "ils"].groupby(["dataset", "L"])
        cells["empty_2s"], cells["empty_brcg"], cells["empty_150s"] = (I.err_2s.median(), I.err_brcg_t.median(),
                                                                       I.err_150s.median())
    cells = cells.sort_index()
    n = len(E)
    md = ["# F14: our error after 2 s, about the time BRCG takes", "",
          f"{n} of {len(jobs()) * 6} runs. CL, 13 CP4IM sets x 6 literal limits x 10 seeds, one core. BRCG (F12): "
          f"one deterministic run per cell, stops when column generation converges; its time: median "
          f"{B.brcg_s.median():.1f} s, {int((B.brcg_s <= 2).sum())} of 78 cells within 2 s, "
          f"{int((B.brcg_s <= 5).sum())} within 5 s, max {B.brcg_s.max():.0f} s. Ours: median over 10 seeds.", "",
          "## Against BRCG, over the 78 (dataset, L) cells (better / equal / worse for ours)", "",
          "| ours | budget | better | equal | worse | sign p |", "| --- | --- | --- | --- | --- | --- |"]
    names = dict(gates="gates, k = 5", itemsets="itemsets, k = 5", kbest="itemsets, best k <= 10",
                 empty="itemsets, k = L, empty start (F13)")
    for arm in ("gates", "itemsets", "kbest", "empty"):
        for kind, lab in (("2s", "2 s"), ("brcg", "BRCG's time"), ("150s", "150 s")):
            c = f"{arm}_{kind}"
            if c not in cells:
                continue
            s = cells[[c, "brcg"]].dropna()
            w, t, l_ = int((s[c] < s.brcg).sum()), int((s[c] == s.brcg).sum()), int((s[c] > s.brcg).sum())
            md.append(f"| {names[arm]} | {lab} | {w} | {t} | {l_} | {_sign(w, l_):.2g} |")
    md += ["", "## What the remaining 148 s buy (cells where the 150 s median is lower than the 2 s median)", ""]
    for arm in ("gates", "itemsets", "kbest", "empty"):
        if f"{arm}_2s" in cells and f"{arm}_150s" in cells:
            s = cells[[f"{arm}_2s", f"{arm}_150s"]].dropna()
            md.append(f"- {names[arm]}: lower at 150 s in {int((s.iloc[:, 1] < s.iloc[:, 0]).sum())} of {len(s)} cells, "
                      f"median relative drop {((s.iloc[:, 0] - s.iloc[:, 1]) / s.iloc[:, 0].clip(lower=1)).median():.1%}.")
    md += ["", "## Median training errors per cell", "", cells.reset_index().to_markdown(index=False, floatfmt="g"), ""]
    os.makedirs(a.summary_dir, exist_ok=True)
    open(os.path.join(a.summary_dir, "F14.md"), "w").write("\n".join(md))
    E.to_csv(os.path.join(a.summary_dir, "f14_runs.csv"), index=False)
    cells.reset_index().to_csv(os.path.join(a.summary_dir, "f14_cells.csv"), index=False)
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "summary", "list"])
    ap.add_argument("--index", type=int, nargs="*", default=[])
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--out", default="results/f14")
    ap.add_argument("--f10", default="results/f10")
    ap.add_argument("--f12", default="results/f12")
    ap.add_argument("--f13-runs", default="reports/summary/f13_runs.csv")
    ap.add_argument("--summary-dir", default="reports/summary")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="testing only")
    a = ap.parse_args()
    if a.part == "list":
        print(len(jobs()))
    elif a.part == "run":
        run(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
