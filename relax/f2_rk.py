#!/usr/bin/env python3
"""F2: a fair comparison with Rückert & Kramer (ICML 2003) on k-term DNF (concept learning) only.

X2 ran their stochastic local search with one noise setting (0.25) and no restarts, against our
descent + ILS. Here both sides get the same treatment:
  * RK's three noise settings (pg1, pg2, ps) are tuned per problem on a grid {0.05, 0.1, 0.25, 0.5}^3
    (short runs, 3 seeds, independent of the final seeds);
  * every method runs as R independent restarts from random models, each with budget / R seconds,
    and reports the best restart (the 2003 algorithm's max-tries x max-flips, by time);
  * methods: ours-full (descent + ILS, all moves), ours-flips (descent + ILS, flips only),
    rk-tuned (tuned noise), rk-0.25 (X2's setting).
Problems:
  * real  : the 13 CP4IM sets, k = 5 terms, full data; 10 seeds; R = 5 restarts x 30 s;
  * planted: noise-free planted k-term DNFs with terms of l items over m binary items, each item
             present with probability p = (1 - 2^(-1/k))^(1/l) so that about half the rows are
             positive. (k, m, l) in {(3, 32, 4), (5, 64, 6), (10, 64, 8), (10, 100, 10)} and
             N in {100, 200, 400, 800, 1600, 3200}: few examples admit many consistent DNFs, many
             examples pin the planted one down. (Uniform items with l = 2-3 were solved by every
             method in milliseconds.) 10 instances per cell; R = 5 restarts x 12 s, stopped at 0 errors.
             Success = a consistent k-term DNF found.

  python relax/f2_rk.py tune --index 0          # real: 0-12, planted: 13-16 (one per (k, m))
  python relax/f2_rk.py real --index 0          # 130 jobs: dataset x seed
  python relax/f2_rk.py planted --index 0       # 240 jobs: (k, m, l, N) x instance
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import ls as LS  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
GRID = [0.05, 0.1, 0.25, 0.5]
PLANT_KML = [(3, 32, 4), (5, 64, 6), (10, 64, 8), (10, 100, 10)]
PLANT_N = [100, 200, 400, 800, 1600, 3200]
REAL_R, REAL_T = 5, 30.0
PLANT_R, PLANT_T = 5, 12.0


def planted_data(k, m, l, n, inst):
    """Noise-free planted k-term DNF, terms of l distinct random items, positive rate about 1/2."""
    rng = np.random.default_rng(1_000_003 * k + 1009 * m + 97 * l + 31 * n + inst)
    terms = [np.sort(rng.choice(m, size=l, replace=False)) for _ in range(k)]
    dens = (1 - 0.5 ** (1 / k)) ** (1 / l)
    X = (rng.random((n, m)) < dens).astype(np.uint8)
    y = np.zeros(n, dtype=np.uint8)
    for t in terms:
        y |= X[:, t].all(axis=1).astype(np.uint8)
    return X, y, [t.tolist() for t in terms]


def best_of(path, k, method, seed, R, T, noise=None, target=None):
    """Best of R independent restarts from random models, T seconds each."""
    best, tot, t_hit = None, 0.0, None
    for r in range(R):
        kw = dict(k=k, start="random", budget=T, seed=seed * 1000 + r, target=target)
        if method == "ours-full":
            res = LS.run_ls(path, "cl", moves="full", **kw)
        elif method == "ours-flips":
            res = LS.run_ls(path, "cl", moves="flips", **kw)
        else:
            res = LS.run_ls(path, "cl", moves="rk", rk_noise=noise, **kw)
        if t_hit is None and target is not None and res["best_err"] <= target:
            t_hit = tot + res["best_s"]
        tot += res["total_s"]
        if best is None or res["best_err"] < best["best_err"]:
            best = res
        if target is not None and best["best_err"] <= target:
            break
    return dict(best_err=best["best_err"], best_s=best["best_s"], total_s=tot, t_hit=t_hit,
                literals=best["literals"])


def tune(a):
    """Pick (pg1, pg2, ps) by the median best error of 3 short runs (seeds 900-902), then by time."""
    os.makedirs(os.path.join(a.out, "tune"), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="f2_")
    try:
        if a.index < len(CP4IM):
            name = CP4IM[a.index]
            probs = [(os.path.join(a.data_dir, name + ".dat"), 5, None)]
            T = a.tune_budget
        else:
            k, m, l = PLANT_KML[a.index - len(CP4IM)]
            name = f"plant_k{k}_m{m}_l{l}"
            probs = []
            for inst in range(3):  # tuning instances 900+, never used in the final runs
                X, y, _ = planted_data(k, m, l, 800, 900 + inst)
                p = os.path.join(tmp, f"{inst}.ombp")
                LS.write_ombp(p, X, y)
                probs.append((p, k, 0))
            T = PLANT_T
        rows = []
        for noise in itertools.product(GRID, repeat=3):
            errs, times = [], []
            for i, (p, k, target) in enumerate(probs if len(probs) > 1 else probs * 3):
                res = LS.run_ls(p, "cl", k=k, moves="rk", start="random", budget=T, seed=900 + i,
                                rk_noise=noise, target=target)
                errs.append(res["best_err"])
                times.append(res["best_s"])
            rows.append(dict(noise=noise, med_err=float(np.median(errs)), mean_err=float(np.mean(errs)),
                             med_s=float(np.median(times))))
            print(name, noise, errs, flush=True)
        rows.sort(key=lambda r: (r["med_err"], r["mean_err"], r["med_s"]))
        with open(os.path.join(a.out, "tune", name + ".json"), "w") as f:
            json.dump(dict(problem=name, best=rows[0]["noise"], grid=rows, budget=T), f)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def tuned(a, name):
    with open(os.path.join(a.out, "tune", name + ".json")) as f:
        return tuple(json.load(f)["best"])


METHODS = ["ours-full", "ours-flips", "rk-tuned", "rk-0.25"]


def noise_of(method, tn):
    return tn if method == "rk-tuned" else (0.25, 0.25, 0.25) if method == "rk-0.25" else None


def real(a):
    ds, seed = CP4IM[a.index // 10], a.index % 10
    out = os.path.join(a.out, "real", f"{ds}_{seed}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = {json.loads(ln)["method"] for ln in open(out)} if os.path.exists(out) else set()
    tn = tuned(a, ds)
    path = os.path.join(a.data_dir, ds + ".dat")
    for mth in METHODS:
        if mth in done:
            continue
        r = best_of(path, 5, mth, seed, REAL_R, REAL_T, noise=noise_of(mth, tn))
        row = dict(dataset=ds, seed=seed, method=mth, restarts=REAL_R, per_restart_s=REAL_T,
                   noise=noise_of(mth, tn), **r)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def planted(a):
    cells = [(k, m, l, n) for (k, m, l) in PLANT_KML for n in PLANT_N]
    (k, m, l, n), inst = cells[a.index // 10], a.index % 10
    out = os.path.join(a.out, "planted", f"k{k}_m{m}_l{l}_N{n}_{inst}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = {json.loads(ln)["method"] for ln in open(out)} if os.path.exists(out) else set()
    tn = tuned(a, f"plant_k{k}_m{m}_l{l}")
    X, y, terms = planted_data(k, m, l, n, inst)
    tmp = tempfile.mkdtemp(prefix="f2_")
    try:
        path = os.path.join(tmp, "d.ombp")
        LS.write_ombp(path, X, y)
        for mth in METHODS:
            if mth in done:
                continue
            r = best_of(path, k, mth, inst, PLANT_R, PLANT_T, noise=noise_of(mth, tn), target=0)
            row = dict(k=k, m=m, l=l, N=n, inst=inst, pos_rate=float(y.mean()), method=mth, restarts=PLANT_R,
                       per_restart_s=PLANT_T, noise=noise_of(mth, tn), solved=r["best_err"] == 0, **r)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tune", "real", "planted"])
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--tune-budget", type=float, default=10.0)
    ap.add_argument("--out", default="results/f2")
    a = ap.parse_args()
    {"tune": tune, "real": real, "planted": planted}[a.mode](a)


if __name__ == "__main__":
    main()
