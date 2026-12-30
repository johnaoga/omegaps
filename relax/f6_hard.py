#!/usr/bin/env python3
"""F6: the gradient where it has its best chance -- hard planted k-term DNFs up to 1e6 rows.

Data: planted DNFs with k = 10 terms of l items (families (m, l) = (64, 8) and (100, 10), item
density so that the positive rate is about 1/2, as F2), N in {3200, 1e4, 3.2e4, 1e5, 3.2e5, 1e6},
label noise 0 or 5 % (an exact 5 % of rows flipped), 5 instances per cell: 120 jobs, one per instance.
Methods, at equal CPU time:
  grad-k   : exact relaxation with k terms, full-batch Adam as X1 (1000 epochs, lr 0.1, logits,
             prototype init 0.3, early stop), rounded at 1/2, then ILS (all moves) for the rest
  grad-2k  : the same with 2k terms, rounded, pruned greedily to k (E9b: drop the term whose removal
             raises the training error least), then ILS for the rest
  hybrid   : the portfolio hybrid (--hybrid, rotating noise) from a random model
  descent  : our ILS (all moves) from a random model
Equal time: both gradient fits run first; T = max(B(N), slower fit + 0.1 B(N)), with B the X1
budget (120 s up to 1e4 rows, 600 s up to 2e5, 1800 s above). Every method has T seconds in total;
a gradient method's fit (training, rounding, pruning; process time) counts against its T.
Clean data stop at 0 errors. Reported: best error, error at the planted model, planted terms
recovered, the gradient's error before local search, traces.

  python relax/f6_hard.py --list
  python relax/f6_hard.py --index 0 --out results/f6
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
import torch  # noqa: E402

import x1_scale as X1  # noqa: E402
from e9_prune import prune  # noqa: E402
from f2_rk import planted_data  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402

K = 10
FAMS = [(64, 8), (100, 10)]
NS = [3200, 10000, 32000, 100000, 320000, 1000000]
NOISE = [0.0, 0.05]
INST = 5


def cells():
    return [dict(m=m, l=l, N=n, noise=z, inst=i) for (m, l) in FAMS for n in NS for z in NOISE for i in range(INST)]


def data(c):
    X, y, terms = planted_data(K, c["m"], c["l"], c["N"], c["inst"])
    flip = np.zeros(len(y), bool)
    if c["noise"] > 0:
        rng = np.random.default_rng(7_919 * c["N"] + 101 * c["m"] + c["inst"])
        flip[rng.choice(len(y), size=int(round(c["noise"] * len(y))), replace=False)] = True
        y = y ^ flip.astype(np.uint8)
    return X, y, terms, int(flip.sum())


def grad_fit(X, y, k, seed):
    """(model at k terms, fit seconds, error after rounding [and pruning], recovered)."""
    m = X.shape[1]
    t0 = time.process_time()
    spec = T.Spec("cl", m, k=k)
    th, curve, eps, _ = X1.train(spec, X, y, seed)
    w = X1.round_half(th)
    err_round = X1.disc_err(spec, w, X, y)
    if k > K:
        spec, w = prune(spec, w, X, y, K)
    err = X1.disc_err(spec, w, X, y)
    return w, time.process_time() - t0, dict(epochs=eps, round_err=err_round, grad_err=err, curve=curve)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int)
    ap.add_argument("--out", default="results/f6")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="testing only")
    a = ap.parse_args()
    C = cells()
    if a.list:
        print(len(C))
        return
    c = C[a.index]
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"{a.index}.jsonl")
    done = {json.loads(ln)["method"] for ln in open(out)} if os.path.exists(out) else set()
    torch.set_num_threads(1)
    X, y, terms, planted_err = data(c)
    n = len(y)
    B = X1.budget(n) * a.budget_scale
    tmp = tempfile.mkdtemp(prefix="f6_")
    path = os.path.join(tmp, "d.ombp")
    LS.write_ombp(path, X, y)
    target = 0 if c["noise"] == 0 else None
    meta = dict(c, k=K, n=n, B=B, planted_error=planted_err)
    try:
        fits = {}
        for name, kk in (("grad-2k", 2 * K), ("grad-k", K)):
            w, secs, info = grad_fit(X, y, kk, c["inst"])
            fits[name] = (w, secs, info)
        Teq = max(B, max(f[1] for f in fits.values()) + 0.1 * B)

        def emit(row):
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({k_: row.get(k_) for k_ in ("N", "noise", "inst", "method", "best_err", "planted_error",
                                                          "recovered", "fit_s", "T")}), flush=True)

        for name, (w, secs, info) in fits.items():
            if name in done:
                continue
            r = LS.run_ls(path, "cl", k=K, moves="full", start=w, budget=max(Teq - secs, 1.0), seed=c["inst"],
                          target=target)
            emit(dict(meta, method=name, T=Teq, fit_s=secs, **info, best_err=r["best_err"],
                      best_s=secs + r["best_s"], ls_s=r["total_s"], recovered=recovered_items(r, terms),
                      trace=[(secs + s, e) for s, _, e in r["trace"]]))
        for name, moves, extra in (("hybrid", "full", ("--hybrid",)), ("descent", "full", ())):
            if name in done:
                continue
            r = LS.run_ls(path, "cl", k=K, moves=moves, start="random", budget=Teq, seed=c["inst"], target=target,
                          extra_args=extra)
            emit(dict(meta, method=name, T=Teq, fit_s=0.0, best_err=r["best_err"], best_s=r["best_s"],
                      ls_s=r["total_s"], recovered=recovered_items(r, terms),
                      trace=[(s, e) for s, _, e in r["trace"]]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def recovered_items(r, terms):
    got = {tuple(sorted(t)) for t in r["model"]["items"]}
    return sum(tuple(sorted(t)) in got for t in terms)


if __name__ == "__main__":
    main()
