#!/usr/bin/env python3
"""F5, X1 part: the portfolio hybrid on X1's large configurations at X1's budgets and seeds.

The 38 configurations of relax/x1_scale.py (indep / corr planted, six real OpenML sets; CL and RL;
k = 5, real also k = 10) x 10 seeds, budget B(n) as in X1. Methods, each a single run of B seconds
from a random start with seed s, exactly like X1's rand_ls (the descent-only parent, reused from
results/x1):
  hybrid : the portfolio (--hybrid, rotating noise: no tuning is possible on these data)
  walk   : Rückert-Kramer walk, noise 0.25 (X2's setting)
  hybrid-tuned is not run: no tuned noise exists for these data.

  python relax/f5_x1.py --list
  python relax/f5_x1.py --index 0 --out results/f5x1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import x1_scale as X1  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402

METHODS = {"hybrid": dict(moves="full", extra=("--hybrid",), noise=None),
           "walk": dict(moves="rk", extra=(), noise=(0.25, 0.25, 0.25))}


def jobs():
    return [dict(c, method=m) for c in X1.configs() for m in METHODS]


def run_job(j, root, workdir):
    tr, te, X, y, planted = X1.get_data(j, root, workdir)
    n, m = X.shape
    B = X1.budget(n)
    res = dict(j, n=int(n), m=int(m), budget=B, pos=int(y.sum()))
    if planted is not None:
        res.update(planted=planted, planted_error=X1.planted_error(X, y, planted))
    spec = METHODS[j["method"]]
    r = LS.run_ls(tr, j["task"], k=j["k"], moves=spec["moves"], start="random", budget=B, seed=j["seed"],
                  test_data=[te] if te else [], rk_noise=spec["noise"], extra_args=spec["extra"])
    res.update(start_err=r["start_err"], ls_err=r["best_err"], ls_best_s=r["best_s"], ls_s=r["total_s"],
               ls_test=X1._test(r), ls_iters=r["iters"], ls_trace=[(s, e) for s, _, e in r["trace"]],
               ls_lits=r["literals"], model=r["model"]["items"])
    if te:
        with open(te, "rb") as f:
            f.read(4)
            import numpy as np
            res["n_test"] = int(np.frombuffer(f.read(8), dtype="<u8")[0])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--root", default=LS.ROOT)
    ap.add_argument("--out", default="results/f5x1")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    J = jobs()
    if a.list:
        print(len(J))
        return
    os.makedirs(os.path.join(a.out, "jobs"), exist_ok=True)
    for i in (a.index if a.index else range(len(J))):
        out = os.path.join(a.out, "jobs", f"{i}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        try:
            res = run_job(J[i], a.root, a.out)
        except Exception as e:  # noqa: BLE001
            import traceback
            res = dict(J[i], error=repr(e), tb=traceback.format_exc()[-2000:])
        res.update(job=i, wall_s=time.time() - t0, host=os.uname().nodename)
        with open(out + ".tmp", "w") as f:
            f.write(json.dumps(res) + "\n")
        os.replace(out + ".tmp", out)
        print(json.dumps({k: res.get(k) for k in ("job", "data", "task", "k", "seed", "method", "ls_err",
                                                  "planted_error", "wall_s", "error")}), flush=True)


if __name__ == "__main__":
    main()
