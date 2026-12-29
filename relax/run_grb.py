#!/usr/bin/env python3
"""Solve one omegaps circuit with Gurobi (exact reference), optionally warm-started.

  python relax/run_grb.py --data data/cp4im/hepa.dat --task rl --k 5 --time-limit 3600 --out r.json
  python relax/run_grb.py ... --warm-start model.json [--hamming 20]     # E3 with Gurobi
  python relax/run_grb.py --data zoo.dat --task cc --k 3 --min-frac 0.1  # E7
  python relax/run_grb.py --data zoo.dat --task bmf --k 5                # E8

The JSON report holds the objective, the dual bound, the gap, the incumbent/bound trajectory
(for primal integrals), the Python check of the solution, and the model (also as on_params,
so `omegaps eval` can re-check it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import export as EX  # noqa: E402
from omegaps_relax import mip_grb as G  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402


def load_model(path):
    doc = json.load(open(path))
    w = {}
    for key in ("A", "S", "L", "R", "C", "alpha"):
        if key in doc:
            w[key] = np.asarray(doc[key], dtype=np.int64)
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", required=True, choices=["cl", "rl", "pdt", "cc", "bmf"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--depth", type=int)
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--M", type=int)
    ap.add_argument("--time-limit", type=float, default=3600)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--warm-start")
    ap.add_argument("--hamming", type=int)
    ap.add_argument("--min-frac", type=float, help="CC: minimum cluster size as a fraction of N")
    ap.add_argument("--desc", action="store_true", help="CC: reward 1/(k*m+1) per selected item (see e7_cluster.py)")
    ap.add_argument("--cv-folds", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-out")
    ap.add_argument("--write-mps", help="path prefix: write <p>.mps and the warm start <p>.mst, do not solve")
    a = ap.parse_args()
    if os.environ.get("GRB_ALLOWED") != "1":
        # The Gurobi WLS academic license allows ~2 concurrent sessions: every Gurobi solve goes
        # through the queue workers of hpc/grb_worker.sbatch, which set GRB_ALLOWED=1.
        print(json.dumps({"skipped": "Gurobi solves must run through hpc/grb_worker.sbatch"}))
        return

    X, y = D.load_dat(a.data)
    Xte = yte = None
    if a.cv_folds:
        folds = D.stratified_folds(y, a.cv_folds, D.CV_SEED)
        X, y, Xte, yte = D.train_test(X, y, folds, a.fold)
    if a.task in ("cc", "bmf"):
        y = None
    n_rows = X.shape[0] if a.task == "bmf" else None
    lam = -1.0 / (a.k * X.shape[1] + 1) if a.desc else 0.0
    spec = T.Spec(a.task, X.shape[1], k=a.k, depth=a.depth, soft=a.soft, M=a.M, n_rows=n_rows, lam=lam)
    min_size = G.ceil_frac(a.min_frac, X.shape[0]) if a.min_frac else None
    warm = load_model(a.warm_start) if a.warm_start else None
    t0 = time.time()
    import resource
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    res = G.solve(spec, X, y, time_limit=a.time_limit, threads=a.threads, warm=warm,
                  log_file=a.log, min_size=min_size, hamming=a.hamming, lam=lam, write=a.write_mps)
    if a.write_mps:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        json.dump(dict(res, wall_s=time.time() - t0), open(a.out, "w"))
        return
    res["wall_s"] = time.time() - t0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    res["cpu_s"] = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    w = res.pop("w")
    n = X.size if a.task == "bmf" else X.shape[0]
    if w is not None:
        res["check_loss"] = T.discrete_loss(spec, w, X, y)
        res["check_ok"] = bool(abs(res["check_loss"] - res["obj"]) < 1e-6 * max(1.0, res["obj"]) + 1e-6)
        if a.task == "cc":
            res["errors"] = float(T.discrete_errors(spec, w, X, None).sum())
            res["n_items"] = w["A"].sum(1).tolist()
            sizes = T.covers(spec, w, X).sum(0)
            res["cluster_sizes"] = sizes.tolist()
            res["feasible_min_size"] = bool(min_size is None or (sizes >= min_size).all())
        if Xte is not None:
            res["test_loss"] = T.discrete_loss(spec, w, Xte, yte) / len(yte)
        res["model"] = {k_: v.tolist() for k_, v in w.items()}
        try:
            res["on_params"] = EX.on_params(spec, w)
        except Exception:  # e.g. CC/BMF layouts or alpha > m
            pass
    res.update(dataset=os.path.splitext(os.path.basename(a.data))[0], task=a.task, k=spec.k,
               depth=spec.depth, soft=a.soft, M=spec.M, time_limit=a.time_limit, threads=a.threads,
               warm_start=a.warm_start, hamming=a.hamming, min_size=min_size, min_frac=a.min_frac, lam=lam,
               n_examples=int(n), error_rate=(res["obj"] / n if res.get("obj") is not None else None),
               cv_folds=a.cv_folds, fold=a.fold, solver="gurobi")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f)
    if a.model_out and w is not None:
        EX.write_model(a.model_out, spec, w, **w) if a.task not in ("cc", "bmf") else \
            json.dump({k_: v.tolist() for k_, v in w.items()}, open(a.model_out, "w"))
    print(json.dumps({k_: res.get(k_) for k_ in ("dataset", "task", "k", "soft", "obj", "bound", "gap",
                                                  "status", "runtime", "check_ok")}))


if __name__ == "__main__":
    main()
