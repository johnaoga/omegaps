#!/usr/bin/env python3
"""Train one relaxed circuit and report relaxed / rounded / polished losses as JSON.

Examples
--------
  # E1: rounding gap of one method on the full dataset
  python relax/run_relax.py --data hepa.dat --task cl --k 5 --method exact --seed 0 --out r.json
  # E5/E10: fold 3 of the omegaps 10-fold CV split (seed 42), with polish
  python relax/run_relax.py --data hepa.dat --task rl --k 5 --method exact --cv-folds 10 --fold 3 --out r.json
  # export the model for omegaps (eval / --warm-start)
  python relax/run_relax.py ... --model-out model.json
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
from omegaps_relax import export as EX  # noqa: E402
from omegaps_relax import relax as R  # noqa: E402
from omegaps_relax import search as SR  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402


def run_one(X, y, task, k=5, depth=None, soft=False, M=None, method="exact", seed=0, epochs=600,
            lr=0.05, lam=0.0, do_polish=True, Xte=None, yte=None, polish_time=None, threads=None,
            param="box", entropy0=0.0, init="uniform", item_scale=0.15):
    if threads:
        torch.set_num_threads(threads)
    n_rows = X.shape[0] if task == "bmf" else None
    spec = T.Spec(task, X.shape[1], k=k, depth=depth, soft=soft, M=M, n_rows=n_rows, lam=lam)
    n = X.size if task == "bmf" else X.shape[0]
    t0 = time.time()
    th, hist = TR.fit(spec, X, y, method=method, seed=seed, epochs=epochs, lr=lr, param=param,
                      entropy0=entropy0, init=init, item_scale=item_scale)
    t_fit = time.time() - t0
    relaxed = hist[-1] / n  # final relaxed objective of the method itself (per example)
    w_native = R.native_round(method, th)
    native = T.discrete_loss(spec, w_native, X, y) / n
    exact_F = T.expected_loss(spec, th, torch.as_tensor(X, dtype=torch.float64),
                              None if y is None else torch.as_tensor(y, dtype=torch.float64)).item() / n
    t1 = time.time()
    w_t1, f_before, f_after = TR.round_t1(spec, th, X, y, check=True)  # T1(a) holds for any theta
    t_round = time.time() - t1
    t1_loss = T.discrete_loss(spec, w_t1, X, y) / n
    out = dict(task=task, k=spec.k, depth=spec.depth, soft=soft, M=spec.M, method=method, seed=seed,
               epochs_run=len(hist), n_examples=int(n), n_binary_params=spec.n_binary(),
               relaxed_obj=relaxed, exact_F_at_theta=exact_F, native_round_loss=native,
               t1_round_loss=t1_loss, gap_native=native - relaxed, fit_s=t_fit, round_s=t_round,
               param=param, entropy0=entropy0, lr=lr, epochs=epochs, init=init, item_scale=item_scale,
               frac_coords=int(sum(((v > 1e-9) & (v < 1 - 1e-9)).sum().item()
                                   for kk, v in th.items() if kk != "alpha")))
    w_final = w_t1
    if do_polish:
        t2 = time.time()
        w_pol, cur, sweeps = TR.polish(spec, w_t1, X, y, time_limit=polish_time)
        out.update(polished_loss=cur / n, polish_sweeps=sweeps, polish_s=time.time() - t2)
        w_final = w_pol
    if task != "bmf":
        out["size"] = SR.model_size(spec, w_final, X)
    if Xte is not None:
        nte = Xte.size if task == "bmf" else Xte.shape[0]
        out["test_loss_native"] = T.discrete_loss(spec, w_native, Xte, yte) / nte
        out["test_loss_final"] = T.discrete_loss(spec, w_final, Xte, yte) / nte
    return out, spec, w_native, w_final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", required=True, choices=["cl", "rl", "pdt", "cc", "bmf"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--depth", type=int)
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--M", type=int, help="largest alpha (default: number of items)")
    ap.add_argument("--method", default="exact", choices=list(R.METHODS) + list(R.EXTRA_METHODS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=0.0, help="size penalty per selected item")
    ap.add_argument("--param", default="logit", choices=["box", "logit"])
    ap.add_argument("--entropy0", type=float, default=0.0, help="deterministic annealing strength")
    ap.add_argument("--init", default="prototype", choices=["uniform", "prototype"])
    ap.add_argument("--item-scale", type=float, default=0.3)
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--polish-time", type=float)
    ap.add_argument("--cv-folds", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1, help="torch threads; keep 1 (small models thrash)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-out")
    a = ap.parse_args()

    has_labels = a.task in ("cl", "rl", "pdt") or True  # CP4IM files always carry a label column
    X, y = D.load_dat(a.data, has_labels=has_labels)
    Xte = yte = None
    if a.cv_folds:
        folds = D.stratified_folds(y, a.cv_folds, D.CV_SEED)
        X, y, Xte, yte = D.train_test(X, y, folds, a.fold)
    if a.task == "bmf":
        y = None
    res, spec, w_native, w_final = run_one(
        X, y, a.task, k=a.k, depth=a.depth, soft=a.soft, M=a.M, method=a.method, seed=a.seed,
        epochs=a.epochs, lr=a.lr, lam=a.lam, do_polish=not a.no_polish, Xte=Xte, yte=yte,
        polish_time=a.polish_time, threads=a.threads, param=a.param, entropy0=a.entropy0,
        init=a.init, item_scale=a.item_scale)
    res.update(dataset=os.path.splitext(os.path.basename(a.data))[0], cv_folds=a.cv_folds, fold=a.fold)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    if a.model_out:
        EX.write_model(a.model_out, spec, w_final, **{k_: v for k_, v in w_final.items()})
    print(json.dumps(res))


if __name__ == "__main__":
    main()
