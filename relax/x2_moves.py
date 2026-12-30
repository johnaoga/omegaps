#!/usr/bin/env python3
"""X2: what makes the search work? Move sets x starts on the 65 circuits, equal time.

Circuits: 13 CP4IM sets x {cl, rl, pdt (depth 2), cl-alpha, rl-alpha}, k = 5, full data (as E13).
Starts (computed once per circuit and seed; their time counts against the budget):
  random    : 1-4 random items per pattern, fair-coin top bits (Rust)
  prototype : 1-4 present items of a random positive row, CL switches on, RL/PDT labels by
              majority (Rust; no gradient)
  gradient  : exact relaxation, 1000 epochs, Adam lr 0.1 on logits, prototype init 0.3, T1 rounding
              (the E2/E13 pipeline without its polish)
  wthresh   : weighted-threshold surrogate (E1; alpha-gates: sigmoid(tau (a.x - E[alpha] + 1/2))),
              same optimiser and init, rounded at 1/2 (its native rounding)
Move sets (Rust, src/solvers/local_search.rs): flips, swaps (= flips + swaps), full (= swaps +
permutations), each as descent + iterated local search; rk = Rückert & Kramer (2003),
noise 0.25 (itemset circuits only). Budget: --budget seconds per run in total (default 150),
i.e. LS gets budget - start time. One job = one (circuit, seed): all starts x move sets.

  python relax/x2_moves.py --list
  python relax/x2_moves.py --index 0 --out results/x2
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
from omegaps_relax import ls as LS  # noqa: E402
from omegaps_relax import relax as R  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
CIRCUITS = [("cl", False), ("rl", False), ("pdt", False), ("cl", True), ("rl", True)]
STARTS = ["random", "prototype", "gradient", "wthresh"]
MOVES = ["flips", "swaps", "full", "rk"]


def jobs(seeds=10):
    return [dict(dataset=ds, task=t, soft=s, seed=seed) for ds in CP4IM for (t, s) in CIRCUITS
            for seed in range(seeds)]


def start_model(j, spec, X, y, start):
    """(model dict or Rust start name, seconds, discrete loss of the start or None)."""
    if start in ("random", "prototype"):
        return start, 0.0, None
    t0 = time.process_time()
    th, _ = TR.fit(spec, X, y, method="exact" if start == "gradient" else "wthresh", seed=j["seed"],
                   epochs=1000, lr=0.1, param="logit", init="prototype", item_scale=0.3)
    if start == "gradient":
        w, _, _ = TR.round_t1(spec, th, X, y, check=False)
    else:
        w = R.native_round("wthresh", th)
    secs = time.process_time() - t0
    return w, secs, T.discrete_loss(spec, w, X, y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--budget", type=float, default=150.0)
    ap.add_argument("--out", default="results/x2")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--gate-kick", action="store_true", help="F1: keep-the-gate restarts on alpha-gate circuits")
    ap.add_argument("--soft-only", action="store_true",
                    help="F1: index runs over the 26 alpha-gate circuits only (260 jobs)")
    ap.add_argument("--moves", nargs="*", default=MOVES)
    a = ap.parse_args()
    J = jobs()
    if a.soft_only:
        J = [j for j in J if j["soft"]]
    if a.list:
        print(len(J))
        return
    torch.set_num_threads(1)
    os.makedirs(os.path.join(a.out, "jobs"), exist_ok=True)
    for i in (a.index if a.index else range(len(J))):
        j = J[i]
        out = os.path.join(a.out, "jobs", f"{i}.jsonl")
        done = set()
        if os.path.exists(out):
            for ln in open(out):
                d = json.loads(ln)
                done.add((d["start"], d["moves"]))
        path = os.path.join(a.data_dir, j["dataset"] + ".dat")
        X, y = D.load_dat(path)
        spec = T.Spec(j["task"], X.shape[1], k=5, depth=2 if j["task"] == "pdt" else None, soft=j["soft"])
        for start in STARTS:
            todo = [mv for mv in a.moves if (start, mv) not in done and not (mv == "rk" and j["soft"])]
            if not todo:
                continue
            w, secs, sloss = start_model(j, spec, X, y, start)
            for mv in todo:
                r = LS.run_ls(path, j["task"], k=5, soft=j["soft"], moves=mv, start=w,
                              budget=max(a.budget - secs, 0.0), seed=j["seed"],
                              gate_kick=a.gate_kick and j["soft"])
                py = T.discrete_loss(spec, r["w"], X, y)
                row = dict(j, job=i, start=start, moves=mv, budget=a.budget, start_s=secs,
                           start_loss=(sloss if sloss is not None else r["start_err"]),
                           first_err=r["first_obj"], first_s=secs + r["first_s"], best_err=r["best_err"],
                           best_s=secs + r["best_s"], iters=r["iters"], evals=r["evals"],
                           trace=[(secs + s, e) for s, _, e in r["trace"]], literals=r["literals"],
                           check=bool(py == r["best_err"]), model=r["model"]["items"],
                           alpha=r["model"].get("alpha"), host=os.uname().nodename,
                           gate_kick=bool(a.gate_kick and j["soft"]))
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(j["dataset"], j["task"], j["soft"], j["seed"], start, mv, row["start_loss"], "->",
                      row["best_err"], f"{secs:.1f}s", flush=True)


if __name__ == "__main__":
    main()
