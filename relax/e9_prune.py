#!/usr/bin/env python3
"""E9b: train with more patterns than needed, then prune back to k (planted-model recovery).

E9 found that with k = 5 the gradient stays 1-2.7x above the planted model's error, while
k >= 10 reaches it. Here, on the E9 N axis (m = 50, planted 5-term DNF, 5 % noise), for each
K in --over: train the exact relaxation with K patterns (1000 epochs), T1, 1-flip polish; then
remove patterns one at a time (the one whose removal raises the training error least) until
k = 5 remain, and polish again (1-flip, then swap/permutation moves). The direct k = 5 run is
repeated for reference. Reports errors against the planted model's error and recovery of the
planted terms (exact itemset match).

  python relax/e9_prune.py --index 0 --out results/e9b      # index: N point x task x seed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from e9_scaling import make  # noqa: E402
from omegaps_relax import search as SR  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402

NS = (1000, 3000, 10000, 30000, 100000, 300000, 1000000)


def drop(spec, w, t):
    """Model with pattern t removed (and the matching Spec)."""
    w2 = {"A": np.delete(w["A"], t, 0)}
    if spec.task == "cl":
        w2["S"] = np.delete(w["S"], t)
    else:
        w2["L"] = np.delete(w["L"], t)  # rl: rule t's label; the default label stays last
    return T.Spec(spec.task, spec.m, k=spec.k - 1), w2


def prune(spec, w, X, y, k):
    while spec.k > k:
        best = None
        for t in range(spec.k):
            s2, w2 = drop(spec, w, t)
            v = T.discrete_loss(s2, w2, X, y)
            if best is None or v < best[0]:
                best = (v, s2, w2)
        _, spec, w = best
    return spec, w


def recovered(w, planted):
    got = {tuple(np.flatnonzero(r).tolist()) for r in w["A"]}
    return sum(tuple(sorted(p)) in got for p in planted)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--over", default="10,20")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--out", default="results/e9b")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    combos = [(N, task, seed) for N in NS for task in ("cl", "rl") for seed in range(3)]
    if a.list:
        print(len(combos))
        return
    N, task, seed = combos[a.index]
    torch.set_num_threads(1)
    m, k = 50, 5
    X, y, planted = make(N, m, seed)
    yp = np.zeros(N, dtype=np.uint8)
    for t in planted:
        yp |= X[:, t].all(1).astype(np.uint8)
    base = dict(N=N, m=m, k=k, task=task, seed=seed, planted_error=int((yp != y).sum()))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"N{N}_{task}_s{seed}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(ln)["K"] for ln in open(path)}
    for K in [k] + [int(v) for v in a.over.split(",")]:
        if K in done:
            continue
        t0 = time.time()
        spec = T.Spec(task, m, k=K)
        th, _ = TR.fit(spec, X, y, seed=seed, epochs=a.epochs, lr=0.1, param="logit",
                       init="prototype", item_scale=0.3)
        fit_s = time.time() - t0
        w, _, _ = TR.round_t1(spec, th, X, y, check=False)
        w, lK, _ = TR.polish(spec, w, X, y)
        res = dict(base, K=K, fit_s=fit_s, loss_K=lK, recovered_K=recovered(w, planted))
        if K > k:
            spec5, w5 = prune(spec, w, X, y, k)
            res["pruned_loss"] = T.discrete_loss(spec5, w5, X, y)
            w5, l5, _ = TR.polish(spec5, w5, X, y)
            res["pruned_polished_loss"] = l5
            w5, l5p, st = SR.polish_plus(spec5, w5, X, y, time_limit=1800)
        else:
            w5, l5 = w, lK
            w5, l5p, st = SR.polish_plus(spec, w5, X, y, time_limit=1800)
            res["pruned_polished_loss"] = l5
        res.update(final_loss=l5p, plus_stats=st, recovered=recovered(w5, planted),
                   total_s=time.time() - t0, model=w5["A"].tolist())
        with open(path, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(json.dumps({k_: res[k_] for k_ in ("N", "task", "seed", "K", "planted_error", "loss_K",
                                                   "pruned_polished_loss", "final_loss", "recovered", "total_s")}),
              flush=True)


if __name__ == "__main__":
    main()
