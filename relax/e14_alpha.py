#!/usr/bin/env python3
"""E14: why do alpha-gates help concept learning but not rule lists?

On the E5/E10 CV folds, for task in {cl, rl}, seed, fold:
  hard        : itemset circuit (exact relaxation, 1000 epochs, T1, 1-flip polish)  [= E10 exact]
  soft        : alpha-gate circuit trained from scratch the same way                 [= E5s]
  soft_from_hard : the hard model rewritten as alpha-gates (alpha_t = |A_t|, the same function),
                then the soft polish (item flips, alpha +-1, joint item+alpha moves). Its training
                error can only be <= hard's, so any test loss against hard is overfitting, not
                optimisation.
For each: train/test error, #literals, and for alpha-gates the ratio alpha_t / |A_t| (1 = AND,
1/|A_t| = OR) of the active patterns.

  python relax/e14_alpha.py --shard 0 --nshards 32 --out results/e14/e14_0.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import search as SR  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
OPT = dict(epochs=1000, lr=0.1, param="logit", init="prototype", item_scale=0.3)


def describe(spec, w, X, y, Xte, yte):
    d = dict(train_err=T.discrete_loss(spec, w, X, y) / len(y), test_err=T.discrete_loss(spec, w, Xte, yte) / len(yte),
             size=SR.model_size(spec, w, X))
    if spec.soft:
        Cv = T.covers(spec, w, X)
        if spec.task == "cl":
            act = (w["S"] == 1) & Cv.any(0)
        else:
            first = np.where(Cv.any(1), Cv.argmax(1), spec.k)
            act = np.isin(np.arange(spec.k), first)
        n_items = w["A"].sum(1)
        d["alpha_ratio"] = [float(w["alpha"][t] / n_items[t]) for t in range(spec.k) if act[t] and n_items[t] > 0]
        d["frac_and"] = float(np.mean([r >= 1 - 1e-9 for r in d["alpha_ratio"]])) if d["alpha_ratio"] else None
        # rows decided by a pattern through a non-AND threshold (some selected item absent)
        cnt = X.astype(np.int64) @ w["A"].T
        partial = Cv & (cnt < n_items[None, :])
        if spec.task == "rl":
            first = np.where(Cv.any(1), Cv.argmax(1), spec.k)
            dec = np.zeros_like(Cv)
            has = first < spec.k
            dec[np.flatnonzero(has), first[has]] = True
            d["frac_rows_partial"] = float((partial & dec).any(1).mean())
        else:
            d["frac_rows_partial"] = float((partial & (w["S"][None, :] == 1)).any(1).mean())
    return d


def run(j, X, y, Xte, yte):
    m = X.shape[1]
    hard = T.Spec(j["task"], m, k=5)
    soft = T.Spec(j["task"], m, k=5, soft=True)
    out = dict(j)
    t0 = time.time()
    th, _ = TR.fit(hard, X, y, seed=j["seed"], **OPT)
    w, _, _ = TR.round_t1(hard, th, X, y, check=False)
    wh, _, _ = TR.polish(hard, w, X, y)
    out["hard"] = describe(hard, wh, X, y, Xte, yte)
    out["hard_s"] = time.time() - t0
    t0 = time.time()
    ws = {k_: v.copy() for k_, v in wh.items()}
    ws["alpha"] = wh["A"].sum(1).astype(np.int64)  # alpha = |A_t|: the same itemset
    assert T.discrete_loss(soft, ws, X, y) == T.discrete_loss(hard, wh, X, y)
    wsh, _, _ = TR.polish(soft, ws, X, y)
    out["soft_from_hard"] = describe(soft, wsh, X, y, Xte, yte)
    out["soft_from_hard_s"] = time.time() - t0
    t0 = time.time()
    th, _ = TR.fit(soft, X, y, seed=j["seed"], **OPT)
    w, _, _ = TR.round_t1(soft, th, X, y, check=False)
    wss, _, _ = TR.polish(soft, w, X, y)
    out["soft"] = describe(soft, wss, X, y, Xte, yte)
    out["soft_s"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", help="comma list (default: the 13 CP4IM sets); X6 uses data/x6")
    a = ap.parse_args()
    torch.set_num_threads(1)
    names = a.datasets.split(",") if a.datasets else CP4IM
    jobs = [dict(dataset=ds, task=t, seed=s, fold=f)
            for ds, t, s, f in itertools.product(names, ["cl", "rl"], range(a.seeds), range(10))][a.shard::a.nshards]
    done = set()
    if os.path.exists(a.out):
        for ln in open(a.out):
            try:
                d = json.loads(ln)
                done.add((d["dataset"], d["task"], d["seed"], d["fold"]))
            except Exception:
                pass
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cache = {}
    for j in jobs:
        if (j["dataset"], j["task"], j["seed"], j["fold"]) in done:
            continue
        if j["dataset"] not in cache:
            cache[j["dataset"]] = D.load_source(os.path.join(a.data_dir, j["dataset"] + ".dat"))
        X, y = cache[j["dataset"]]
        folds = D.stratified_folds(y, 10, D.CV_SEED)
        Xtr, ytr, Xte, yte = D.train_test(X, y, folds, j["fold"])
        try:
            res = run(j, Xtr, ytr, Xte, yte)
        except Exception as e:
            res = dict(j, error=repr(e), trace=traceback.format_exc()[-1500:])
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
