#!/usr/bin/env python3
"""X0: check the Rust local search against both evaluators.

For each of the 65 circuits (13 CP4IM sets x cl, rl, pdt, cl-alpha, rl-alpha), every move set
and a few seeds, run omegaps-ls briefly and recompute the error of its best model with the
Python evaluator (tasks.discrete_loss) and with `omegaps eval` (on_params export). Also starts
from a model given as JSON (round trip of the model format).

  python relax/x0_ls_check.py --budget 1 --seeds 2 --out results/x0/check.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import export as EX  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
CIRCUITS = [("cl", False), ("rl", False), ("pdt", False), ("cl", True), ("rl", True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--omegaps", default=os.path.join(LS.ROOT, "target", "release", "omegaps"))
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    bad = n = 0
    with open(a.out, "w") as fo:
        for ds in CP4IM:
            path = os.path.join(a.data_dir, ds + ".dat")
            X, y = D.load_dat(path)
            for task, soft in CIRCUITS:
                spec = T.Spec(task, X.shape[1], k=5, depth=2 if task == "pdt" else None, soft=soft)
                for moves in ("flips", "swaps", "full") + (() if soft else ("rk",)):
                    for seed in range(a.seeds):
                        start = "random" if seed % 2 == 0 else "prototype"
                        r = LS.run_ls(path, task, k=5, soft=soft, moves=moves, start=start, budget=a.budget, seed=seed)
                        w = r["w"]
                        py = T.discrete_loss(spec, w, X, y)
                        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                            mp = f.name
                        EX.write_model(mp, spec, w)
                        rs = EX.omegaps_eval(a.omegaps, spec, path, mp)["error"]
                        os.remove(mp)
                        # round trip: start from the model itself, descent only, zero budget
                        r2 = LS.run_ls(path, task, k=5, soft=soft, moves="flips", start=w, budget=0.0, seed=seed)
                        ok = (r["best_err"] == py == rs) and r2["start_err"] == r["best_err"]
                        n += 1
                        bad += not ok
                        row = dict(dataset=ds, task=task, soft=soft, moves=moves, seed=seed, start=start,
                                   ls=r["best_err"], python=py, omegaps=rs, roundtrip=r2["start_err"], ok=ok,
                                   iters=r["iters"], evals=r["evals"])
                        fo.write(json.dumps(row) + "\n")
                        if not ok:
                            print("MISMATCH", row, flush=True)
    print(f"{n} runs, {bad} mismatches")
    if bad:  # fail closed (audit A1)
        sys.exit(1)


if __name__ == "__main__":
    main()
