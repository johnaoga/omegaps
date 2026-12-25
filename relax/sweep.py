#!/usr/bin/env python3
"""Run a named grid of relaxation experiments, sharded, appending one JSON line per run.

  python relax/sweep.py --grid e1 --data-dir data/cp4im --out e1.jsonl --shard 0 --nshards 4
  python relax/sweep.py --grid e1 --list            # print the grid size and exit

Grids
-----
e1    rounding gap: 13 CP4IM sets x {cl, rl, pdt} x 5 relaxations x seeds, full training data
e2g   E2 gradient side: 13 sets x {cl, rl, pdt, cl-soft, rl-soft} x 4 inits x seeds (exact)
e5s   E5 our side with alpha-gates: 13 sets x {cl, rl} soft x seeds x 10 CV folds
e10   stability: 13 sets x {cl, rl} x {exact, wthresh} x 10 seeds x 10 CV folds (test accuracy)
e10h  the two-phase hybrid on the E10 grid (held-out accuracy of the best E1 variant)
e12   size vs accuracy: 13 sets x {cl, rl, cl-soft} x k in {1,2,3,5,10} x seeds x 10 folds
Finished (dataset, task, method, seed, fold) keys already in --out are skipped, so a killed
job can simply be resubmitted.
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

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import relax as R  # noqa: E402
from run_relax import run_one  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
TASK_K = {"cl": dict(k=5), "rl": dict(k=5), "pdt": dict(depth=2)}
OPT = dict(param="logit", lr=0.1, epochs=1000, init="prototype", item_scale=0.3)


def grid(name, seeds):
    if name == "e1":
        for ds, task, method, seed in itertools.product(CP4IM, TASK_K, R.METHODS, range(seeds)):
            yield dict(dataset=ds, task=task, method=method, seed=seed, fold=-1)
    elif name == "e1h":  # follow-up: two-phase hybrid on the E1 grid
        for ds, task, seed in itertools.product(CP4IM, TASK_K, range(seeds)):
            yield dict(dataset=ds, task=task, method="hybrid", seed=seed, fold=-1)
    elif name == "e2g":  # E2 gradient side: initialisation study on every circuit of E2/E3
        inits = [("uniform", 0.15), ("prototype", 0.1), ("prototype", 0.3), ("prototype", 0.5)]
        circuits = [("cl", False), ("rl", False), ("pdt", False), ("cl", True), ("rl", True)]
        for ds, (task, soft), (init, sc), seed in itertools.product(CP4IM, circuits, inits, range(seeds)):
            yield dict(dataset=ds, task=task, method="exact", seed=seed, fold=-1, soft=soft,
                       init=init, item_scale=sc)
    elif name == "e5s":  # E5 our side, alpha-gate circuits on the CV split (exact relaxation)
        for ds, task, seed, fold in itertools.product(CP4IM, ["cl", "rl"], range(seeds), range(10)):
            yield dict(dataset=ds, task=task, method="exact", seed=seed, fold=fold, soft=True)
    elif name == "e10h":  # follow-up: the two-phase hybrid on the E10 CV grid (held-out accuracy)
        for ds, task, seed, fold in itertools.product(CP4IM, ["cl", "rl"], range(seeds), range(10)):
            yield dict(dataset=ds, task=task, method="hybrid", seed=seed, fold=fold)
    elif name == "e12":  # follow-up: size against accuracy, k sweep (exact relaxation, CV)
        for ds, (task, soft), kk, seed, fold in itertools.product(
                CP4IM, [("cl", False), ("rl", False), ("cl", True)], [1, 2, 3, 5, 10], range(seeds), range(10)):
            yield dict(dataset=ds, task=task, method="exact", seed=seed, fold=fold, soft=soft, kk=kk)
    elif name == "e10":
        for ds, task, method, seed, fold in itertools.product(CP4IM, ["cl", "rl"], ["exact", "wthresh"],
                                                              range(seeds), range(10)):
            yield dict(dataset=ds, task=task, method=method, seed=seed, fold=fold)
    else:
        raise ValueError(name)


def key(d):
    # soft/init/item_scale only enter the key when they differ from the E1/E10 defaults, so
    # result files written before these fields existed still resume correctly
    extra = ()
    if d.get("soft") or d.get("init", OPT["init"]) != OPT["init"] or \
            d.get("item_scale", OPT["item_scale"]) != OPT["item_scale"]:
        extra = (bool(d.get("soft")), d.get("init"), d.get("item_scale"))
    if "kk" in d:  # e12: the number of patterns varies
        extra = extra + ("k", d["kk"])
    return (d["dataset"], d["task"], d["method"], d["seed"], d["fold"]) + extra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--datasets", help="comma-separated subset")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    jobs = list(grid(a.grid, a.seeds))
    if a.datasets:
        keep = set(a.datasets.split(","))
        jobs = [j for j in jobs if j["dataset"] in keep]
    jobs = jobs[a.shard::a.nshards]
    if a.list:
        print(len(jobs), "runs in this shard")
        return
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                try:
                    done.add(key(json.loads(line)))
                except Exception:
                    pass
    cache = {}
    for j in jobs:
        if key(j) in done:
            continue
        ds = j["dataset"]
        if ds not in cache:
            cache[ds] = D.load_dat(os.path.join(a.data_dir, f"{ds}.dat"))
        X, y = cache[ds]
        Xte = yte = None
        if j["fold"] >= 0:
            folds = D.stratified_folds(y, 10, D.CV_SEED)
            X, y, Xte, yte = D.train_test(X, y, folds, j["fold"])
        t0 = time.time()
        try:
            opt = dict(OPT)
            opt.update({k_: j[k_] for k_ in ("init", "item_scale") if k_ in j})
            tk = dict(TASK_K[j["task"]])
            if "kk" in j:
                tk["k"] = j["kk"]
            res, *_ = run_one(X, y, j["task"], method=j["method"], seed=j["seed"], Xte=Xte, yte=yte,
                              threads=a.threads, soft=j.get("soft", False), **tk, **opt)
            res.update(j)
            res["wall_s"] = time.time() - t0
        except Exception as e:  # keep the sweep going; record the failure
            res = dict(j, error=repr(e), trace=traceback.format_exc()[-1500:])
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
