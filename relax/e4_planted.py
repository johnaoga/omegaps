#!/usr/bin/env python3
"""E4: planted m-of-n concepts. Do learned alpha-gates recover them, and how far do DNFs get?

Data: N train + N test examples with d independent fair-coin features. The target is
[x_J has at least m ones] for a random set J of n features, flipped with probability `noise`.
m = n is the control (a plain conjunction), where alpha-gates should bring no gain.

Learners (all with the exact relaxation, T1 rounding and 1-flip polish):
  alpha-k1   : concept learning with one alpha-gate pattern
  dnf-k      : concept learning with k itemset patterns, k in --dnf-k
Output: one JSON line per (learner, seed) with train/test error, model size and recovery.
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

from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402


def make(n_ex, d, J, m, noise, rng):
    X = (rng.random((n_ex, d)) < 0.5).astype(np.uint8)
    y = (X[:, J].sum(1) >= m).astype(np.uint8)
    flip = rng.random(n_ex) < noise
    y[flip] ^= 1
    return X, y


def fit_eval(spec, Xtr, ytr, Xte, yte, seed, restarts, **kw):
    best = None
    for r in range(restarts):
        th, _ = TR.fit(spec, Xtr, ytr, seed=1000 * seed + r, **kw)
        w, _, _ = TR.round_t1(spec, th, Xtr, ytr)
        w, cur, _ = TR.polish(spec, w, Xtr, ytr)
        if best is None or cur < best[1]:
            best = (w, cur)
    w, cur = best
    return w, cur / len(ytr), T.discrete_loss(spec, w, Xte, yte) / len(yte)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--d", type=int, default=30)
    ap.add_argument("--n", type=int, default=10, help="size of the planted set J")
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--dnf-k", default="1,2,5,10")
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kw = dict(param="logit", lr=0.1, epochs=a.epochs, init="prototype", item_scale=0.3)
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        J = np.sort(rng.choice(a.d, size=a.n, replace=False))
        Xtr, ytr = make(a.n_train, a.d, J, a.m, a.noise, rng)
        Xte, yte = make(a.n_train, a.d, J, a.m, a.noise, rng)
        base = dict(d=a.d, n=a.n, m=a.m, noise=a.noise, seed=seed, n_train=a.n_train,
                    min_dnf_terms=math.comb(a.n, a.m), J=J.tolist(),
                    positive_rate=float(ytr.mean()))
        learners = [("alpha-k1", T.Spec("cl", a.d, k=1, soft=True, M=a.d))]
        learners += [(f"dnf-k{k}", T.Spec("cl", a.d, k=k)) for k in map(int, a.dnf_k.split(","))]
        for name, spec in learners:
            t0 = time.time()
            w, tr, te = fit_eval(spec, Xtr, ytr, Xte, yte, seed, a.restarts, **kw)
            sel = (w["A"] == 1) & (w["S"][:, None] == 1)
            res = dict(base, learner=name, train_error=tr, test_error=te, secs=time.time() - t0,
                       n_literals=int(sel.sum()), n_terms=int((w["S"] == 1).sum()))
            if spec.soft:
                items = np.flatnonzero(w["A"][0]).tolist()
                res.update(items=items, alpha=int(w["alpha"][0]),
                           recovered=bool(items == J.tolist() and int(w["alpha"][0]) == a.m
                                          and w["S"][0] == 1))
            with open(a.out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(json.dumps({k_: res[k_] for k_ in ("learner", "seed", "train_error", "test_error",
                                                      "n_literals", "secs")}), flush=True)


if __name__ == "__main__":
    main()
