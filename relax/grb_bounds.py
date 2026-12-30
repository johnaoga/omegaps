#!/usr/bin/env python3
"""Certificates and lower bounds with Gurobi (follow-up to E2/E3: MIP lower bounds stay at 0).

Why the bound is 0: in every formulation the LP relaxation reaches 0 errors with fractional
selections (e.g. cl, k >= 2: A = S = c = 1/2 satisfies every linking constraint and lets each
positive row reach out = 1 through two half-covered patterns while negatives stay at 0), so the
root bound is 0 and only branching can raise it.

Modes (one call = one circuit; JSON lines appended to --out):
  cert   : local optimality certificates. Solve the MIP inside the Hamming ball of radius r around
           a model (--warm). Proved optimal with the model's own loss = no better model within r
           flips (an r-local optimum); a lower objective = an improvement was found.
  cutoff : global certificate attempt. Cold MIP with Cutoff = --best - 1: "infeasible" proves
           that no model has fewer errors than --best.
  lbdec  : decomposition lower bound. Rows are ordered by nearest-neighbour chaining (similar rows
           together, so conflicting rows share a block) and cut into blocks of --block rows;
           OPT >= sum over blocks of each block's optimum (a model's errors split over the blocks),
           and a block's MIP dual bound is a valid substitute when it is not solved. The bound is
           then imposed (objective >= LB) on a MIP warm-started from --warm, to compare with the
           E3 Gurobi warm run without it.

  python relax/grb_bounds.py cert --data hepa.dat --task rl --k 5 --warm model.json --radii 5,20 --out c.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import mip_grb as G  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from run_grb import load_model  # noqa: E402


def chain_order(X, seed=0):
    """Nearest-neighbour chaining in Hamming distance (greedy tour over the rows)."""
    n = len(X)
    Xi = X.astype(np.int16)
    left = np.ones(n, bool)
    cur = 0
    order = [cur]
    left[cur] = False
    for _ in range(n - 1):
        idx = np.flatnonzero(left)
        d = np.abs(Xi[idx] - Xi[cur]).sum(1)
        cur = int(idx[np.argmin(d)])
        order.append(cur)
        left[cur] = False
    return np.asarray(order)


def summary(res, keep=("status", "obj", "bound", "gap", "runtime", "proved_optimal", "sol_count")):
    return {k_: res.get(k_) for k_ in keep}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["cert", "cutoff", "lbdec"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", required=True, choices=["cl", "rl", "pdt"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--depth", type=int)
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--warm")
    ap.add_argument("--radii", default="5,20")
    ap.add_argument("--best", type=float)
    ap.add_argument("--block", type=int, default=40)
    ap.add_argument("--block-time", type=float, default=30)
    ap.add_argument("--time-limit", type=float, default=300)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("GRB_THREADS", "1")))
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.environ.get("GRB_ALLOWED") != "1":
        print(json.dumps({"skipped": "Gurobi solves must run through hpc/grb_worker.sbatch"}))
        return
    X, y = D.load_dat(a.data)
    spec = T.Spec(a.task, X.shape[1], k=a.k, depth=a.depth, soft=a.soft)
    base = dict(dataset=os.path.splitext(os.path.basename(a.data))[0], task=a.task, soft=a.soft, k=spec.k,
                mode=a.mode, tag=a.tag, threads=a.threads)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)

    def emit(d):
        with open(a.out, "a") as f:
            f.write(json.dumps(dict(base, **d)) + "\n")
        print(json.dumps(d), flush=True)

    if a.mode == "cert":
        w0 = load_model(a.warm)
        l0 = T.discrete_loss(spec, w0, X, y)
        for r in [int(v) for v in a.radii.split(",")]:
            res = G.solve(spec, X, y, time_limit=a.time_limit, threads=a.threads, warm=w0, hamming=r)
            obj = res.get("obj")
            emit(dict(radius=r, model_loss=l0, warm=a.warm, **summary(res),
                      certified=bool(res.get("proved_optimal") and obj is not None and obj >= l0 - 1e-6),
                      improved=bool(obj is not None and obj < l0 - 1e-6)))
    elif a.mode == "cutoff":
        res = G.solve(spec, X, y, time_limit=a.time_limit, threads=a.threads, cutoff=a.best - 1 + 1e-6)
        # status 6 = CUTOFF: no solution with objective <= best - 1 exists (proved)
        emit(dict(best_known=a.best, **summary(res), proved_no_better=bool(res["status"] == 6),
                  found_better=bool(res.get("obj") is not None and res["obj"] <= a.best - 1 + 1e-6)))
    else:
        t0 = time.time()
        rows, pos, neg = G._merge_rows(X, y)
        lb_dup = float(np.minimum(pos, neg).sum())
        order = chain_order(X)
        blocks, lb, n_opt = [], 0.0, 0
        for b0 in range(0, len(order), a.block):
            idx = order[b0:b0 + a.block]
            res = G.solve(spec, X[idx], y[idx], time_limit=a.block_time, threads=a.threads)
            bnd = res.get("bound") or 0.0
            val = res["obj"] if res.get("proved_optimal") else math.ceil(bnd - 1e-6)
            n_opt += int(bool(res.get("proved_optimal")))
            lb += val
            blocks.append(val)
        lb = max(lb, lb_dup)
        lb_s = time.time() - t0
        w0 = load_model(a.warm) if a.warm else None
        l0 = T.discrete_loss(spec, w0, X, y) if w0 is not None else None
        res = G.solve(spec, X, y, time_limit=a.time_limit, threads=a.threads, warm=w0, lower_bound=lb)
        emit(dict(lb_dup=lb_dup, lb_dec=lb, block=a.block, n_blocks=len(blocks), blocks_proved=n_opt,
                  block_values=blocks, lb_s=lb_s, model_loss=l0, warm=a.warm, **summary(res),
                  trajectory=res.get("trajectory")))


if __name__ == "__main__":
    main()
