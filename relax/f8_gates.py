#!/usr/bin/env python3
"""F8: search in the space of m-of-n gates.

Two questions:
  (a) does the example-driven walk, extended to alpha-gates (--gate-walk, with --hybrid), help on gate
      circuits, as Rückert-Kramer's walk does on DNFs?
  (b) does searching over gates and tightening them to ANDs (--gate-space) help on DNFs?

Parts:
  gates   : ten planted gates over 64 items, 5-of-8, 8-of-10 and 9-of-10, N in {800, 1600, 3200, 1e4}, label noise
            0 or 5 %, 10 instances: 240 jobs. Best of 5 random restarts x 12 s, stopped at 0 errors on clean data.
  alpha   : the 26 alpha circuits of X2 at X2's budget, 1 x 150 s, 10 seeds: 260 jobs. Baseline: F1's gate restarts.
  planted : the 240 F2 DNF instances, 5 x 12 s, stopped at 0 errors (as F5): 240 jobs.
  real    : 13 CP4IM x {cl, rl, pdt}, k = 5, 10 seeds, 1 x 150 s (X2 budget, as F5): 390 jobs.
Every method of a job starts from the same seeds and gets the same time.

  python relax/f8_gates.py gates --index 0
  python relax/f8_gates.py summary            # writes reports/summary/F8.md and f8_runs.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from f2_rk import CP4IM, PLANT_KML, PLANT_N, planted_data  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402

K = 10
SHAPES = [(8, 5), (10, 8), (10, 9)]  # (items, threshold)
GN = [800, 1600, 3200, 10000]
NOISE = [0.0, 0.05]
GATE_METHODS = {"gate-kick": ("--gate-kick",),
                "gate-hybrid": ("--gate-kick", "--hybrid", "--gate-walk")}
AND_METHODS = {"hybrid": ("--hybrid",),
               "gate-space": ("--gate-space",),
               "gate-space-walk": ("--gate-space", "--gate-walk", "--hybrid")}
JOBS = {"gates": len(SHAPES) * len(GN) * len(NOISE) * 10, "alpha": 260, "planted": 240, "real": 390}


def planted_gates(k, m, n, a, N, noise, inst):
    """k planted a-of-n gates over m items, item density such that about half the rows are positive."""
    rng = np.random.default_rng([k, m, n, a, N, inst, 77])
    gates = [np.sort(rng.choice(m, n, replace=False)) for _ in range(k)]
    target, lo, hi = 1 - 0.5 ** (1 / k), 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        q = sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(a, n + 1))
        lo, hi = (p, hi) if q < target else (lo, p)
    X = (rng.random((N, m)) < p).astype(np.uint8)
    y = np.zeros(N, np.uint8)
    for g in gates:
        y |= (X[:, g].sum(1) >= a).astype(np.uint8)
    flips = rng.choice(N, int(round(noise * N)), replace=False)
    y[flips] ^= 1
    return X, y, len(flips)


def best_of(path, R, T, seed_fn, target, extra, **kw):
    best, tot = None, 0.0
    for r in range(R):
        res = LS.run_ls(path, start="random", budget=T, seed=seed_fn(r), target=target, extra_args=extra, **kw)
        if best is None or res["best_err"] < best["best_err"]:
            best = dict(best_err=res["best_err"], best_s=tot + res["best_s"], literals=res["literals"])
        tot += res["total_s"]
        if target is not None and best["best_err"] <= target:
            break
    return dict(best, total_s=tot)


def job(a):
    i, tmp, target, planted_err = a.index, None, None, None
    if a.part == "gates":
        cells = [(s, n, z) for s in SHAPES for n in GN for z in NOISE]
        ((n, thr), N, noise), inst = cells[i // 10], i % 10
        X, y, planted_err = planted_gates(K, 64, n, thr, N, noise, inst)
        meta = dict(family=f"{thr}-of-{n}", N=N, noise=noise, inst=inst, planted_err=planted_err)
        target = 0 if noise == 0 else None
        kw, R, T, methods = dict(task="cl", k=K, soft=True), 5, 12.0, GATE_METHODS
        seed_fn = lambda r: inst * 1000 + r  # noqa: E731
    elif a.part == "planted":
        cells = [(k, m, l, n) for (k, m, l) in PLANT_KML for n in PLANT_N]
        (k, m, l, N), inst = cells[i // 10], i % 10
        X, y, _ = planted_data(k, m, l, N, inst)
        meta = dict(family=f"k{k} m{m} l{l}", N=N, noise=0.0, inst=inst, planted_err=0)
        target, kw, R, T, methods = 0, dict(task="cl", k=k), 5, 12.0, AND_METHODS
        seed_fn = lambda r: inst * 1000 + r  # noqa: E731
    else:
        tasks = ["cl", "rl"] if a.part == "alpha" else ["cl", "rl", "pdt"]
        ds, task, seed = CP4IM[i // (10 * len(tasks))], tasks[(i // 10) % len(tasks)], i % 10
        meta = dict(family=f"{ds} {task}", inst=seed)
        kw, R, T = dict(task=task, k=5, depth=2, soft=a.part == "alpha"), 1, 150.0
        methods = GATE_METHODS if a.part == "alpha" else AND_METHODS
        seed_fn = lambda r: seed  # noqa: E731
        path = os.path.join(a.data_dir, ds + ".dat")
    if a.part in ("gates", "planted"):
        tmp = tempfile.mkdtemp(prefix="f8_")
        path = os.path.join(tmp, "d.ombp")
        LS.write_ombp(path, X, y)
    out = os.path.join(a.out, a.part, f"{i}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = {json.loads(ln)["method"] for ln in open(out)} if os.path.exists(out) else set()
    try:
        for name, extra in methods.items():
            if name in done:
                continue
            r = best_of(path, R, T * a.budget_scale, seed_fn, target, extra, **kw)
            row = dict(meta, part=a.part, method=name, restarts=R, per_restart_s=T * a.budget_scale, **r)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def summary(a):
    import pandas as pd
    from scipy.stats import binomtest

    rows = [json.loads(ln) for p in glob.glob(os.path.join(a.out, "*", "*.jsonl")) for ln in open(p)]
    d = pd.DataFrame(rows)
    os.makedirs("reports/summary", exist_ok=True)
    d.to_csv("reports/summary/f8_runs.csv", index=False)
    L = ["# F8: search in the space of m-of-n gates", ""]
    for part, base in (("gates", "gate-kick"), ("alpha", "gate-kick"), ("planted", "hybrid"), ("real", "hybrid")):
        q = d[d.part == part]
        if q.empty:
            continue
        L += [f"## {part} ({q.inst.size // q.method.nunique()} of {JOBS[part]} jobs)", ""]
        keys = ["family"] if part in ("alpha", "real") else ["family", "N", "noise"]
        P = q.pivot_table(index=keys + ["inst"], columns="method", values="best_err").dropna()
        if part in ("gates", "planted"):
            e = q.assign(ok=q.best_err <= q.planted_err).pivot_table(index=keys, columns="method", values="ok", aggfunc="sum")
            L += ["Instances at or below the planted error (of 10):", "", e.reset_index().to_markdown(index=False), ""]
        else:
            P = P.groupby(level=keys).median()
            L += ["Median errors over seeds:", "", P.reset_index().to_markdown(index=False), ""]
        for m in P.columns.drop(base):
            w, t, l_ = (P[m] < P[base]).sum(), (P[m] == P[base]).sum(), (P[m] > P[base]).sum()
            p = binomtest(int(w), int(w + l_)).pvalue if w + l_ else 1.0
            L.append(f"- {m} against {base}: {w} better, {t} equal, {l_} worse (sign test p = {p:.2g}).")
        L.append("")
    with open("reports/summary/F8.md", "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=[*JOBS, "summary"])
    ap.add_argument("--index", type=int)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--out", default="results/f8")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="testing only")
    a = ap.parse_args()
    summary(a) if a.part == "summary" else job(a)


if __name__ == "__main__":
    main()
