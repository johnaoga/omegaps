#!/usr/bin/env python3
"""E8: Boolean matrix factorisation (gradient side and ASSO baseline).

Methods per (dataset, k):
  exact        exact relaxation (logit Adam), block T1 rounding, block polish; best of seeds
  asso         ASSO (Miettinen et al. 2008), best threshold tau in 0.1..1.0
  asso+polish  ASSO followed by the same block polish
omegaps greedy / HiGHS MIP and Gurobi are run from the sbatch script on the same matrix
(the CP4IM item columns; the class label is dropped).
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

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import extras as XT  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-out", help="best model (for a Gurobi warm start)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    X, _ = D.load_dat(a.data)
    ds = os.path.splitext(os.path.basename(a.data))[0]
    n, d = X.shape
    spec = T.Spec("bmf", d, k=a.k, n_rows=n)
    base = dict(dataset=ds, k=a.k, n=int(n), d=int(d), cells=int(n * d), ones=int(X.sum()))
    best = None

    def emit(**kw):
        row = dict(base, **kw)
        row["error_rate"] = row["error"] / (n * d)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(ds, a.k, kw.get("method"), kw.get("seed"), row["error"], flush=True)

    for seed in range(a.seeds):
        t0 = time.time()
        th, hist = TR.fit(spec, X, None, seed=seed, epochs=a.epochs, lr=0.1, param="logit")
        fit_s = time.time() - t0
        w, f0, f1 = XT.round_t1_bmf(th, X)
        t1 = T.discrete_loss(spec, w, X, None)
        w, err, sweeps = XT.polish_bmf(w, X)
        assert abs(err - T.discrete_loss(spec, w, X, None)) < 1e-6
        emit(method="exact", seed=seed, relaxed=hist[-1], F_before=f0, t1_round=t1, error=err,
             polish_sweeps=sweeps, fit_s=fit_s, secs=time.time() - t0)
        if best is None or err < best[0]:
            best = (err, w)
    t0 = time.time()
    err, tau, R, C = XT.asso_best(X, a.k)
    emit(method="asso", seed=-1, tau=tau, error=float(err), secs=time.time() - t0)
    w, err2, sweeps = XT.polish_bmf({"R": R, "C": C}, X)
    emit(method="asso+polish", seed=-1, tau=tau, error=err2, polish_sweeps=sweeps, secs=time.time() - t0)
    if err2 < best[0]:
        best = (err2, w)
    if a.model_out:
        with open(a.model_out, "w") as f:
            json.dump({k_: v.tolist() for k_, v in best[1].items()} | {"error": best[0]}, f)


if __name__ == "__main__":
    main()
