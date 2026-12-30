#!/usr/bin/env python3
"""E4 pilot: which initialisation lets the alpha-gate learner recover a planted m-of-n concept?

One (n, m, noise) configuration per call; every (init variant, seed) pair is one JSON line with
the best-of-restarts training error, test error and whether (J, m) was recovered exactly.
Used to choose the restart schedule of e4_planted.py before the full cluster run.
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

from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402
from e4_planted import make  # noqa: E402

VARIANTS = {
    "proto0.3-one": dict(init="prototype", item_scale=0.3, alpha_init="one"),
    "unif0.15-one": dict(init="uniform", item_scale=0.15, alpha_init="one"),
    "unif0.5-one": dict(init="uniform", item_scale=0.5, alpha_init="one"),
    "unif0.5-flat": dict(init="uniform", item_scale=0.5, alpha_init="flat"),
    "unif0.5-mid": dict(init="uniform", item_scale=0.5, alpha_init="mid"),
    "unif0.3-flat": dict(init="uniform", item_scale=0.3, alpha_init="flat"),
    "unif0.5-one-ent": dict(init="uniform", item_scale=0.5, alpha_init="one", entropy0=0.05),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--d", type=int, default=30)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        J = np.sort(rng.choice(a.d, size=a.n, replace=False))
        Xtr, ytr = make(a.n_train, a.d, J, a.m, a.noise, rng)
        Xte, yte = make(a.n_train, a.d, J, a.m, a.noise, rng)
        spec = T.Spec("cl", a.d, k=1, soft=True, M=a.d)
        for name, kw in VARIANTS.items():
            t0 = time.time()
            best, per = None, []
            for r in range(a.restarts):
                th, _ = TR.fit(spec, Xtr, ytr, seed=1000 * seed + r, param="logit", lr=0.1,
                               epochs=a.epochs, **kw)
                w, _, _ = TR.round_t1(spec, th, Xtr, ytr)
                w, cur, _ = TR.polish(spec, w, Xtr, ytr)
                per.append(cur)
                if best is None or cur < best[1]:
                    best = (w, cur)
            w, cur = best
            items = np.flatnonzero(w["A"][0]).tolist()
            res = dict(n=a.n, m=a.m, noise=a.noise, seed=seed, variant=name, restarts=a.restarts,
                       epochs=a.epochs, train_error=cur / len(ytr),
                       test_error=T.discrete_loss(spec, w, Xte, yte) / len(yte),
                       restart_train_errors=[c / len(ytr) for c in per], items=items,
                       alpha=int(w["alpha"][0]), J=J.tolist(),
                       recovered=bool(items == J.tolist() and int(w["alpha"][0]) == a.m and w["S"][0] == 1),
                       positive_rate=float(ytr.mean()), secs=time.time() - t0)
            with open(a.out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(name, seed, res["train_error"], res["recovered"], f"{res['secs']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
