#!/usr/bin/env python3
"""X4: does better optimisation generalise? E5 rerun with local-search models, k and a size
penalty chosen by inner cross-validation, and an equal size limit for checklists and one alpha-gate.

Outer split: the omegaps 10-fold CV (stratified, seed 42), the folds of E5. For each dataset, fold
and model family, on the outer training part:
  fixed : k = 5 (pdt depth 2), lambda = 0, the E5 setting
  cv    : (k or depth, lambda) chosen by stratified 5-fold inner CV (mean inner test error; ties
          go to the smaller model), then refit on the whole outer training part
Families and grids (lambda = cost per selected item, in training errors):
  cl, rl        k in {1, 2, 3, 5, 8, 10}      lambda in {0, 0.5, 1, 2}
  pdt           depth in {1, 2, 3}            lambda in {0, 0.5, 1, 2}
  cl_a, rl_a    k in {1, 2, 3, 5} alpha-gates lambda in {0, 0.5, 1, 2}
  gate10        one alpha-gate (cl_a, k = 1) with at most 10 items -- the checklist MIP's limit
                in E5 (MaxNumFeatureConstraint <= 10)            lambda in {0, 0.5, 1, 2}
Fits: Rust local search, all moves, random start. Inner fits: 1 seed, --inner-budget s. Refits:
best of 3 seeds by training objective, --budget s each. One job = (dataset, family, fold).

  python relax/x4_cv.py --list
  python relax/x4_cv.py --index 0 --out results/x4
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402
from omegaps_relax import search as SR  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
LAMS = (0.0, 0.5, 1.0, 2.0)
FAMILIES = {
    "cl": dict(task="cl", soft=False, sizes=(1, 2, 3, 5, 8, 10), fixed=5),
    "rl": dict(task="rl", soft=False, sizes=(1, 2, 3, 5, 8, 10), fixed=5),
    "pdt": dict(task="pdt", soft=False, sizes=(1, 2, 3), fixed=2),
    "cl_a": dict(task="cl", soft=True, sizes=(1, 2, 3, 5), fixed=5),
    "rl_a": dict(task="rl", soft=True, sizes=(1, 2, 3, 5), fixed=5),
    "gate10": dict(task="cl", soft=True, sizes=(1,), fixed=1, max_items=10),
}


def jobs():
    return [dict(dataset=ds, family=f, fold=i) for ds in CP4IM for f in FAMILIES for i in range(10)]


def fit(path, fam, size, lam, budget, seeds, test=()):
    """Best of `seeds` LS runs by training objective. size = k (pdt: depth)."""
    best = None
    for s in range(seeds):
        r = LS.run_ls(path, fam["task"], k=size if fam["task"] != "pdt" else 5, depth=size if fam["task"] == "pdt" else 2,
                      soft=fam["soft"], moves="full", start="random", budget=budget, seed=s, lam=lam,
                      max_items=fam.get("max_items"), test_data=test)
        if best is None or r["best_obj"] < best["best_obj"] - 1e-9:
            best = r
    return best


def spec_of(fam, size, m, lam=0.0):
    if fam["task"] == "pdt":
        return T.Spec("pdt", m, depth=size, lam=lam)
    return T.Spec(fam["task"], m, k=size, soft=fam["soft"], lam=lam)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--inner-budget", type=float, default=3.0)
    ap.add_argument("--budget", type=float, default=10.0)
    ap.add_argument("--out", default="results/x4")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    J = jobs()
    if a.list:
        print(len(J))
        return
    os.makedirs(os.path.join(a.out, "jobs"), exist_ok=True)
    for i in (a.index if a.index is not None else range(len(J))):
        j = J[i]
        out = os.path.join(a.out, "jobs", f"{i}.json")
        if os.path.exists(out):
            continue
        fam = FAMILIES[j["family"]]
        X, y = D.load_dat(os.path.join(a.data_dir, j["dataset"] + ".dat"))
        folds = D.stratified_folds(y, 10, D.CV_SEED)
        Xtr, ytr, Xte, yte = D.train_test(X, y, folds, j["fold"])
        tmp = tempfile.mkdtemp(prefix="x4_")
        t0 = time.time()
        try:
            ptr, pte = os.path.join(tmp, "train.ombp"), os.path.join(tmp, "test.ombp")
            LS.write_ombp(ptr, Xtr, ytr)
            LS.write_ombp(pte, Xte, yte)
            inner = D.stratified_folds(ytr, 5, 1000 + j["fold"])
            ipaths = []
            for f in range(5):
                a_, b_, c_, d_ = D.train_test(Xtr, ytr, inner, f)
                p1, p2 = os.path.join(tmp, f"in{f}_tr.ombp"), os.path.join(tmp, f"in{f}_te.ombp")
                LS.write_ombp(p1, a_, b_)
                LS.write_ombp(p2, c_, d_)
                ipaths.append((p1, p2, len(d_)))
            grid = []
            for size, lam in itertools.product(fam["sizes"], LAMS):
                errs = []
                for p1, p2, nte in ipaths:
                    r = fit(p1, fam, size, lam, a.inner_budget, 1, test=[p2])
                    errs.append(r["test"][0]["errors"])
                grid.append(dict(size=size, lam=lam, inner_err=float(np.sum(errs)),
                                 inner_acc=1 - float(np.sum(errs)) / len(ytr)))
            # smallest inner error; ties -> smaller size, then larger lambda
            sel = min(grid, key=lambda g: (g["inner_err"], g["size"], -g["lam"]))
            res = dict(j, n_train=int(len(ytr)), n_test=int(len(yte)), grid=grid, sel_size=sel["size"],
                       sel_lam=sel["lam"])
            for mode, (size, lam) in (("fixed", (fam["fixed"], 0.0)), ("cv", (sel["size"], sel["lam"]))):
                r = fit(ptr, fam, size, lam, a.budget, 3, test=[pte])
                spec = spec_of(fam, size, X.shape[1])
                w = r["w"]
                assert T.discrete_loss(spec, w, Xtr, ytr) == r["best_err"]
                sz = SR.model_size(spec, w, Xtr)
                res[mode] = dict(size=size, lam=lam, train_err=r["best_err"], test_err=r["test"][0]["errors"],
                                 train_acc=1 - r["best_err"] / len(ytr), test_acc=1 - r["test"][0]["errors"] / len(yte),
                                 n_patterns=sz["n_patterns"], n_literals=sz["n_literals"],
                                 alpha=sz["alpha"], model=r["model"]["items"])
            res["wall_s"] = time.time() - t0
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        with open(out + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(out + ".tmp", out)
        print(j, {m: (res[m]["size"], res[m]["lam"], round(res[m]["test_acc"], 4), res[m]["n_literals"])
                  for m in ("fixed", "cv")}, f"{res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
