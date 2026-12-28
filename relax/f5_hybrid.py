#!/usr/bin/env python3
"""F5: Rückert-Kramer target-driven moves as a hybrid move type in our local search.

F2 found RK's target-driven walk far better on consistent (noise-free) planted k-term DNFs, and our
best-improvement descent + ILS as good or better on noisy real data. Two hybrids (src/solvers/local_search.rs):
  H1 (ils+rk)  : our descent + ILS; an ILS kick is either a burst of L RK steps or the usual pattern
                 re-draw, chosen adaptively by each kick type's success rate (--rk-kick L --rk-mix=-1)
  H2 (rk+desc) : RK's walk with an exact best-improvement descent (all moves) every P steps
                 (--moves rk --rk-polish-every P)
Methods: ours-full, rk-tuned, H1, H2 -- RK noise (pg1, pg2, ps) as tuned in F2 for that problem (RL/PDT
use the dataset's CL-tuned noise). Same protocol as F2: best of 5 independent random restarts, equal
time per restart.
Problems:
  real    : 13 CP4IM x {cl, rl, pdt (depth 2)}, k = 5, 10 seeds, 5 x 30 s   -- 390 jobs (one per seed)
  planted : the 240 F2 instances, 5 x 12 s, stopped at 0 errors              -- 240 jobs

  python relax/f5_hybrid.py real --index 0
  python relax/f5_hybrid.py planted --index 0
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from f2_rk import CP4IM, PLANT_KML, PLANT_N, planted_data  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402

RK_KICK, RK_POLISH = 500, 2000
METHODS = {"ours-full": dict(moves="full", extra=()),
           "rk-tuned": dict(moves="rk", extra=()),
           "H1": dict(moves="full", extra=("--rk-kick", str(RK_KICK), "--rk-mix=-1")),
           "H2": dict(moves="rk", extra=("--rk-polish-every", str(RK_POLISH)))}
TASKS = ["cl", "rl", "pdt"]


def tuned(f2_dir, name):
    with open(os.path.join(f2_dir, "tune", name + ".json")) as f:
        return tuple(json.load(f)["best"])


def best_of(path, task, k, method, seed, R, T, noise, target=None):
    spec = METHODS[method]
    best, tot, t_hit = None, 0.0, None
    for r in range(R):
        res = LS.run_ls(path, task, k=k, depth=2, moves=spec["moves"], start="random", budget=T,
                        seed=seed * 1000 + r, target=target, rk_noise=noise, extra_args=spec["extra"])
        if t_hit is None and target is not None and res["best_err"] <= target:
            t_hit = tot + res["best_s"]
        tot += res["total_s"]
        if best is None or res["best_err"] < best["best_err"]:
            best = res
        if target is not None and best["best_err"] <= target:
            break
    return dict(best_err=best["best_err"], best_s=best["best_s"], total_s=tot, t_hit=t_hit, literals=best["literals"])


def run_jobs(a):
    if a.mode == "real":
        ds, task, seed = CP4IM[a.index // 30], TASKS[(a.index // 10) % 3], a.index % 10
        out = os.path.join(a.out, "real", f"{ds}_{task}_{seed}.jsonl")
        path, k, target, R, T = os.path.join(a.data_dir, ds + ".dat"), 5, None, 5, 30.0
        noise = tuned(a.f2, ds)
        meta = dict(dataset=ds, task=task, seed=seed)
        tmp = None
    else:
        cells = [(k, m, l, n) for (k, m, l) in PLANT_KML for n in PLANT_N]
        (k, m, l, n), inst = cells[a.index // 10], a.index % 10
        out = os.path.join(a.out, "planted", f"k{k}_m{m}_l{l}_N{n}_{inst}.jsonl")
        X, y, _ = planted_data(k, m, l, n, inst)
        tmp = tempfile.mkdtemp(prefix="f5_")
        path = os.path.join(tmp, "d.ombp")
        LS.write_ombp(path, X, y)
        task, seed, target, R, T = "cl", inst, 0, 5, 12.0
        noise = tuned(a.f2, f"plant_k{k}_m{m}_l{l}")
        meta = dict(k=k, m=m, l=l, N=n, inst=inst)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = {json.loads(ln)["method"] for ln in open(out)} if os.path.exists(out) else set()
    try:
        for mth in METHODS:
            if mth in done:
                continue
            r = best_of(path, task, k, mth, seed, R, T, noise, target)
            row = dict(meta, method=mth, noise=noise, restarts=R, per_restart_s=T,
                       solved=(r["best_err"] == 0) if target is not None else None, **r)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["real", "planted"])
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--f2", default="results/f2", help="F2 results (tuned RK noise)")
    ap.add_argument("--out", default="results/f5")
    a = ap.parse_args()
    run_jobs(a)


if __name__ == "__main__":
    main()
