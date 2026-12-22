#!/usr/bin/env python3
"""E11: is the relaxation needed? The same rounding and local search from cheaper starts.

For every circuit of E2 (13 CP4IM sets x cl, rl, pdt, cl-soft, rl-soft; full data), each start is
followed by the same 1-flip polish (the E2 pipeline) and then by polish_plus (swap and permutation
moves, see omegaps_relax/search.py):
  grad1000 : exact relaxation, 1000 epochs, T1 rounding     (the E2 pipeline, prototype init 0.3)
  grad100  : the same with 100 epochs
  grad10   : the same with 10 epochs
  init     : T1 rounding of the prototype initialisation itself (0 epochs)
  random   : a random discrete model (1-4 random items per pattern, random top layer)
Seeds 0-9 for every start; random also gets seeds 10-99 so that best-of-n can be compared at equal
total time. One JSON line per run with time and losses at each stage.

  python relax/e11_ablation.py --shard 0 --nshards 64 --out results/e11/e11_0.jsonl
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
CIRCUITS = [("cl", False), ("rl", False), ("pdt", False), ("cl", True), ("rl", True)]
STARTS = {"grad1000": 1000, "grad100": 100, "grad10": 10, "init": 0, "random": None}


def grid():
    for ds, (task, soft) in itertools.product(CP4IM, CIRCUITS):
        for start in STARTS:
            for seed in range(100 if start == "random" else 10):
                yield dict(dataset=ds, task=task, soft=soft, start=start, seed=seed)


def key(d):
    return (d["dataset"], d["task"], d["soft"], d["start"], d["seed"])


def run(j, X, y):
    spec = T.Spec(j["task"], X.shape[1], k=5, depth=2 if j["task"] == "pdt" else None, soft=j["soft"])
    t0 = time.time()
    res = dict(j)
    ep = STARTS[j["start"]]
    if ep is None:
        w = SR.random_model(spec, X, y, np.random.default_rng(j["seed"]))
        res["start_loss"] = T.discrete_loss(spec, w, X, y)
    else:
        if ep == 0:
            th = spec.init(j["seed"], item_scale=0.3, X=X, y=y, how="prototype")
        else:
            th, _ = TR.fit(spec, X, y, seed=j["seed"], epochs=ep, lr=0.1, param="logit",
                           init="prototype", item_scale=0.3)
        res["fit_s"] = time.time() - t0
        w, _, _ = TR.round_t1(spec, th, X, y, check=False)
        res["start_loss"] = T.discrete_loss(spec, w, X, y)
    res["start_s"] = time.time() - t0
    t1 = time.time()
    w1, l1, _ = TR.polish(spec, w, X, y)
    res.update(polished_loss=l1, polish_s=time.time() - t1)
    t2 = time.time()
    w2, l2, st = SR.polish_plus(spec, w1, X, y, time_limit=300)
    res.update(plus_loss=l2, plus_s=time.time() - t2, plus_stats=st, total_s=time.time() - t0,
               size_polished=SR.model_size(spec, w1, X), n=int(len(y)))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--datasets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    jobs = list(grid())
    if a.datasets:
        jobs = [j for j in jobs if j["dataset"] in set(a.datasets.split(","))]
    jobs = jobs[a.shard::a.nshards]
    if a.list:
        print(len(jobs))
        return
    done = set()
    if os.path.exists(a.out):
        for ln in open(a.out):
            try:
                done.add(key(json.loads(ln)))
            except Exception:
                pass
    cache = {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for j in jobs:
        if key(j) in done:
            continue
        if j["dataset"] not in cache:
            cache[j["dataset"]] = D.load_dat(os.path.join(a.data_dir, j["dataset"] + ".dat"))
        X, y = cache[j["dataset"]]
        try:
            res = run(j, X, y)
        except Exception as e:
            res = dict(j, error=repr(e), trace=traceback.format_exc()[-1500:])
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
