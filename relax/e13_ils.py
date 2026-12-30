#!/usr/bin/env python3
"""E13: stronger discrete search after the gradient (small-data gap to Gurobi), at equal time.

For every E2 circuit (13 CP4IM sets x cl, rl, pdt, cl-soft, rl-soft; full data) and seed:
  start=grad   : exact relaxation (1000 epochs, prototype 0.3), T1, 1-flip polish   [E2 pipeline]
  start=random : a random discrete model, 1-flip polish
then polish_plus (swap + permutation moves) and iterated local search until --budget seconds
have passed since the start of the run (so both starts get the same total time).
Losses are logged after each stage, with the ILS trace (seconds, best loss).

  python relax/e13_ils.py --shard 0 --nshards 64 --budget 150 --out results/e13/e13_0.jsonl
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


def grid(seeds):
    for ds, (task, soft), start, seed in itertools.product(CP4IM, CIRCUITS, ("grad", "random"), range(seeds)):
        yield dict(dataset=ds, task=task, soft=soft, start=start, seed=seed)


def key(d):
    return (d["dataset"], d["task"], d["soft"], d["start"], d["seed"])


def run(j, X, y, budget):
    spec = T.Spec(j["task"], X.shape[1], k=5, depth=2 if j["task"] == "pdt" else None, soft=j["soft"])
    t0 = time.time()
    res = dict(j, budget=budget, n=int(len(y)))
    if j["start"] == "grad":
        th, _ = TR.fit(spec, X, y, seed=j["seed"], epochs=1000, lr=0.1, param="logit",
                       init="prototype", item_scale=0.3)
        w, _, _ = TR.round_t1(spec, th, X, y, check=False)
    else:
        w = SR.random_model(spec, X, y, np.random.default_rng(j["seed"]))
    res["start_loss"] = T.discrete_loss(spec, w, X, y)
    w, l1, _ = TR.polish(spec, w, X, y)
    res.update(polished_loss=l1, polished_s=time.time() - t0)
    w, l2, st = SR.polish_plus(spec, w, X, y)
    res.update(plus_loss=l2, plus_s=time.time() - t0, plus_stats=st)
    left = max(0.0, budget - (time.time() - t0))
    wb, lb, trace, iters = SR.ils(spec, w, X, y, budget_s=left, seed=j["seed"])
    off = res["plus_s"]
    res.update(ils_loss=lb, ils_iters=iters, ils_trace=[(off + s, v) for s, v in trace],
               total_s=time.time() - t0, size=SR.model_size(spec, wb, X),
               model={k_: v.tolist() for k_, v in wb.items()})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--budget", type=float, default=150.0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--datasets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    jobs = list(grid(a.seeds))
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
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cache = {}
    for j in jobs:
        if key(j) in done:
            continue
        if j["dataset"] not in cache:
            cache[j["dataset"]] = D.load_dat(os.path.join(a.data_dir, j["dataset"] + ".dat"))
        X, y = cache[j["dataset"]]
        try:
            res = run(j, X, y, a.budget)
        except Exception as e:
            res = dict(j, error=repr(e), trace=traceback.format_exc()[-1500:])
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
