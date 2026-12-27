#!/usr/bin/env python3
"""F3: get out of the remaining local-search traps (memo follow-up).

Traps: on X1 real data some seeds of random-start ILS stop at a worse plateau (poker RL k = 5: 9 of
10 seeds at 47.56 % while one reaches 45.52 %), and on X2 the median of several alpha-gate circuits
stays above the best known error (ttt RL-alpha: 89 against 13). Variants, all at the original budget
(X1: B = 600 / 1800 s; X2: 150 s), random starts, all moves, gate-kick restarts on alpha circuits:
  base      : descent + ILS (one pattern perturbed per kick) -- X1's rand_ls / X2's random+full
  kick2     : two patterns perturbed per kick
  restart   : base + a fresh random model after B/10 s (X2: 10 s) without a new best
  kick2+rs  : both
  subpolish : (X1 only) rounds of [ILS on 20,000 random training rows for B/30 s, then ILS on the
              full data from that model for B/15 s], best round kept; the subsample beat full-data
              ILS on 4 X1 configurations
Problems: X1 -- poker RL k 5 / 10, covtype RL k 5 / 10, higgs RL k 10, census RL k 10 (seeds that
disagree in X1); X2 -- the 9 alpha circuits whose median missed the best known error.

  python relax/f3_traps.py --list
  python relax/f3_traps.py --index 0 --out results/f3
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import ls as LS  # noqa: E402

X1_CFG = [("poker", "rl", 5), ("poker", "rl", 10), ("covtype", "rl", 5), ("covtype", "rl", 10),
          ("higgs", "rl", 10), ("census", "rl", 10)]
X2_CFG = [("ttt", "rl"), ("spli", "rl"), ("spli", "cl"), ("aust", "rl"), ("aust", "cl"), ("hecl", "cl"),
          ("hecl", "rl"), ("prtu", "rl"), ("soyb", "cl")]  # all alpha-gate circuits, k = 5
X1_VAR = ["base", "kick2", "restart", "kick2+rs", "subpolish"]
X2_VAR = ["base", "kick2", "restart", "kick2+rs"]


def jobs():
    J = [dict(kind="x1", data=d, task=t, k=k, seed=s, variant=v) for (d, t, k) in X1_CFG
         for s in range(10) for v in X1_VAR]
    J += [dict(kind="x2", data=d, task=t, k=5, seed=s) for (d, t) in X2_CFG for s in range(10)]
    return J


def budget(n):  # as relax/x1_scale.py
    return 60.0 if n <= 1000 else 120.0 if n <= 10000 else 600.0 if n <= 200000 else 1800.0


def read_ombp(path):
    from x1_scale import read_ombp as r
    return r(path)


def variant_kw(v, ra):
    return dict(kick_size=2 if v in ("kick2", "kick2+rs") else 1,
                restart_after=ra if v in ("restart", "kick2+rs") else None)


def run_x1(j, a):
    d = os.path.join(a.root, "data", "x1")
    tr, te = os.path.join(d, j["data"] + "_train.ombp"), os.path.join(d, j["data"] + "_test.ombp")
    X, y = read_ombp(tr)
    n, n_te = len(y), len(read_ombp(te)[1])
    B = budget(n)
    t0 = time.time()
    if j["variant"] != "subpolish":
        r = LS.run_ls(tr, j["task"], k=j["k"], moves="full", start="random", budget=B, seed=j["seed"],
                      test_data=[te], **variant_kw(j["variant"], B / 10))
        return dict(B=B, n=n, best_err=r["best_err"], err=100 * r["best_err"] / n,
                    test=100 * r["test"][0]["errors"] / n_te, best_s=r["best_s"], iters=r["iters"],
                    trace=[(s, e) for s, _, e in r["trace"]], secs=time.time() - t0)
    tmp = tempfile.mkdtemp(prefix="f3_")
    try:
        rng = np.random.default_rng(5000 + j["seed"])
        best, rounds, trace = None, [], []
        while time.time() - t0 < B - 5:
            left = B - (time.time() - t0)
            idx = np.sort(rng.choice(n, size=min(20000, n), replace=False))
            sp = os.path.join(tmp, "sub.ombp")
            LS.write_ombp(sp, X[idx], y[idx])
            r1 = LS.run_ls(sp, j["task"], k=j["k"], moves="full", start="random", budget=min(B / 30, left),
                           seed=j["seed"] * 1000 + len(rounds))
            left = B - (time.time() - t0)
            if left < 1:
                break
            r2 = LS.run_ls(tr, j["task"], k=j["k"], moves="full", start=r1["w"], budget=min(B / 15, left),
                           seed=j["seed"] * 1000 + len(rounds), test_data=[te])
            rounds.append(r2["best_err"])
            if best is None or r2["best_err"] < best["best_err"]:
                best = r2
                trace.append((time.time() - t0, r2["best_err"]))
        return dict(B=B, n=n, best_err=best["best_err"], err=100 * best["best_err"] / n,
                    test=100 * best["test"][0]["errors"] / n_te, rounds=rounds, trace=trace,
                    secs=time.time() - t0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_x2(j, a, out):
    path = os.path.join(a.root, "data", "cp4im", j["data"] + ".dat")
    done = {json.loads(ln)["variant"] for ln in open(out)} if os.path.exists(out) else set()
    for v in X2_VAR:
        if v in done:
            continue
        r = LS.run_ls(path, j["task"], k=5, soft=True, moves="full", start="random", budget=150.0,
                      seed=j["seed"], gate_kick=True, **variant_kw(v, 10.0))
        row = dict(j, variant=v, budget=150.0, best_err=r["best_err"], best_s=r["best_s"], iters=r["iters"],
                   trace=[(s, e) for s, _, e in r["trace"]], literals=r["literals"])
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("data", "task", "seed", "variant", "best_err")}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results/f3")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    J = jobs()
    if a.list:
        print(len(J), "jobs:", sum(j["kind"] == "x1" for j in J), "x1,", sum(j["kind"] == "x2" for j in J), "x2")
        return
    os.makedirs(os.path.join(a.out, "jobs"), exist_ok=True)
    for i in (a.index if a.index is not None else range(len(J))):
        j = J[i]
        out = os.path.join(a.out, "jobs", f"{i}.jsonl")
        if j["kind"] == "x2":
            run_x2(j, a, out)
            continue
        if os.path.exists(out):
            continue
        row = dict(j, job=i, **run_x1(j, a))
        with open(out, "w") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("data", "task", "k", "seed", "variant", "err", "test")}), flush=True)


if __name__ == "__main__":
    main()
