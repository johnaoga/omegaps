#!/usr/bin/env python3
"""X5: separate representation from search in the m-of-n study (E4 rerun with local search).

planted : the E4 configurations (d = 30 fair-coin bits, target [x_J has >= m ones], |J| = n in
          {6, 10, 14}, every m in 1..n, noise in {0, 0.05, 0.1}, 2,000 train / 2,000 test rows,
          seeds 0-4, the E4 generator). Learners, all with the Rust local search (all moves,
          random starts, best of --restarts runs of --budget s by training error):
            alpha-k1  one alpha-gate (cl, k = 1)
            dnf-k     k-term DNF (cl), k in {1, 2, 5, 10, 20}
cube    : the best k = 20 DNF local search finds on the full cube {0,1}^n (every point once =
          the uniform distribution), best of 5 runs of --cube-budget s: an upper bound on the
          population optimum, to compare with Proposition 3's lower bound and with E4T's
          gradient-found DNFs.

  python relax/x5_mofn.py planted --index 0 --out results/x5     # 90 configurations
  python relax/x5_mofn.py cube --index 0 --out results/x5        # 30 (n, m)
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from e4_planted import make  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402

PLANTED = [(n, m, noise) for noise in (0.0, 0.05, 0.1) for n in (6, 10, 14) for m in range(1, n + 1)]
CUBE = [(n, m) for n in (6, 10, 14) for m in range(1, n + 1)]


def best_of(path, task, k, soft, budget, restarts, test=(), gate_kick=False):
    best = None
    for r in range(restarts):
        res = LS.run_ls(path, task, k=k, soft=soft, moves="full", start="random", budget=budget, seed=r,
                        test_data=test, gate_kick=gate_kick and soft)
        if best is None or res["best_err"] < best["best_err"]:
            best = res
    return best


def planted(a):
    n, m, noise = PLANTED[a.index]
    out = os.path.join(a.out, "planted", f"n{n}_m{m}_noise{noise}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {(d["seed"], d["learner"]) for d in map(json.loads, open(out))}
    tmp = tempfile.mkdtemp(prefix="x5_")
    try:
        for seed in range(5):
            rng = np.random.default_rng(seed)  # the E4 generator, draw for draw
            J = np.sort(rng.choice(30, size=n, replace=False))
            Xtr, ytr = make(2000, 30, J, m, noise, rng)
            Xte, yte = make(2000, 30, J, m, noise, rng)
            ptr, pte = os.path.join(tmp, "tr.ombp"), os.path.join(tmp, "te.ombp")
            LS.write_ombp(ptr, Xtr, ytr)
            LS.write_ombp(pte, Xte, yte)
            learners = [("alpha-k1", 1, True)] + [(f"dnf-k{k}", k, False) for k in (1, 2, 5, 10, 20)]
            if a.alpha_only:
                learners = learners[:1]
            for name, k, soft in learners:
                if (seed, name) in done:
                    continue
                t0 = time.time()
                r = best_of(ptr, "cl", k, soft, a.budget, a.restarts, test=[pte], gate_kick=a.gate_kick)
                w = r["w"]
                sel = (w["A"] == 1) & (w["S"][:, None] == 1)
                row = dict(n=n, m=m, noise=noise, seed=seed, d=30, n_train=2000, J=J.tolist(),
                           min_dnf_terms=math.comb(n, m), learner=name, k=k,
                           train_error=r["best_err"] / 2000, test_error=r["test"][0]["errors"] / 2000,
                           n_literals=int(sel.sum()), n_terms=int((w["S"] == 1).sum()),
                           secs=time.time() - t0, budget=a.budget, restarts=a.restarts,
                           gate_kick=bool(a.gate_kick and soft))
                if soft:
                    items = np.flatnonzero(w["A"][0]).tolist()
                    row.update(items=items, alpha=int(w["alpha"][0]),
                               recovered=bool(items == J.tolist() and int(w["alpha"][0]) == m and w["S"][0] == 1))
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps({k_: row[k_] for k_ in ("n", "m", "noise", "seed", "learner", "test_error")}),
                      flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cube(a):
    n, m = CUBE[a.index]
    out = os.path.join(a.out, "cube", f"n{n}_m{m}.json")
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    X = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.uint8)
    y = (X.sum(1) >= m).astype(np.uint8)
    tmp = tempfile.mkdtemp(prefix="x5c_")
    try:
        p = os.path.join(tmp, "cube.ombp")
        LS.write_ombp(p, X, y)
        runs = []
        for r in range(5):
            res = LS.run_ls(p, "cl", k=20, moves="full", start="random", budget=a.cube_budget, seed=r)
            runs.append(res["best_err"])
            if r == 0 or res["best_err"] <= min(runs):
                model = res["model"]["items"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    C = math.comb(n, m)
    lb = max(0, C - 20) / ((n - m + 1) * 2 ** n)
    row = dict(n=n, m=m, C=C, k=20, ub_ls=min(runs) / 2 ** n, runs=runs, lb_k20=lb, budget=a.cube_budget,
               model=model)
    json.dump(row, open(out, "w"))
    print(n, m, f"lb {lb:.4f}  ls {row['ub_ls']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["planted", "cube"])
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--cube-budget", type=float, default=300.0)
    ap.add_argument("--out", default="results/x5")
    ap.add_argument("--gate-kick", action="store_true", help="F1: keep-the-gate restarts for the alpha-gate")
    ap.add_argument("--alpha-only", action="store_true",
                    help="only the alpha-gate (equal-time rerun against E4: --restarts 15 --budget 10)")
    a = ap.parse_args()
    planted(a) if a.mode == "planted" else cube(a)


if __name__ == "__main__":
    main()
