#!/usr/bin/env python3
"""E7: exactly-one conceptual clustering with a minimum cluster size (gradient side).

For each seed: (a) the original CP 2019 objective without the size constraint (shows the
degenerate optimum), (b) the Lagrangian exact relaxation with |cover_t| >= ceil(min_frac * N),
T1 rounding of G_mu and constrained 1-flip polish. The Gurobi reference is run_grb.py --task cc.
Also reports agreement with the class labels (purity, NMI) of the examples covered by exactly
one cluster, as a sanity check that the clusters are not arbitrary.
"""
from __future__ import annotations

import argparse
import json
import math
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


def label_agreement(spec, w, X, y):
    Cv = T.covers(spec, w, X)
    one = Cv.sum(1) == 1
    if one.sum() == 0:
        return dict(purity=None, nmi=None, frac_exactly_one=0.0)
    assign = Cv[one].argmax(1)
    yy = y[one]
    pur = sum(np.bincount(yy[assign == c], minlength=2).max() for c in np.unique(assign)) / len(yy)
    try:
        from sklearn.metrics import normalized_mutual_info_score as nmi
        v = float(nmi(yy, assign))
    except Exception:
        v = None
    return dict(purity=float(pur), nmi=v, frac_exactly_one=float(one.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-frac", type=float, default=0.1)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--polish-time", type=float, default=600)
    ap.add_argument("--desc", action="store_true",
                    help="lexicographic descriptive objective: errors first, then maximise the total "
                         "#items of the descriptions (reward 1/(k*m+1) per item, < one error in total)")
    ap.add_argument("--method", default="lagrangian", choices=["lagrangian", "auglag", "lagrangian+repair"],
                    help="auglag: augmented Lagrangian + repair (follow-up); lagrangian+repair: the E7 "
                         "Lagrangian with the same repair step (ablation). Both skip the unconstrained run.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    X, y = D.load_dat(a.data)
    ds = os.path.splitext(os.path.basename(a.data))[0]
    lam = -1.0 / (a.k * X.shape[1] + 1) if a.desc else 0.0
    spec = T.Spec("cc", X.shape[1], k=a.k, lam=lam)
    s = int(math.ceil(a.min_frac * X.shape[0]))
    for seed in range(a.seeds):
        base = dict(dataset=ds, k=a.k, min_frac=a.min_frac, min_size=s, seed=seed, n=int(X.shape[0]),
                    objective="desc" if a.desc else "cp2019", lam=lam)
        if a.method != "lagrangian":
            if a.method == "auglag":
                r, w = XT.solve_cc_auglag(spec, X, s, seed=seed, epochs=a.epochs, polish_time=a.polish_time)
            else:
                r, w = XT.solve_cc_minsize(spec, X, s, seed=seed, epochs=a.epochs, polish_time=a.polish_time)
                r["feasible_before_repair"] = r["feasible"]
                r["repair_dropped"] = 0
                if not r["feasible"]:
                    pen = XT.size_penalty_np(spec, s, float(X.shape[0] + 1))
                    w, r["repair_dropped"] = XT.repair_min_size(spec, w, X, s, extra=pen)
                    w, r["polished_constrained_loss"], _ = TR.polish_generic(spec, w, X, None, extra=pen,
                                                                             time_limit=a.polish_time)
                    sizes = T.covers(spec, w, X).sum(0)
                    r.update(errors=float(T.discrete_errors(spec, w, X, None).sum()),
                             feasible=bool((sizes >= s).all()), cluster_sizes=sizes.tolist(),
                             n_items=w["A"].sum(1).tolist())
            res = dict(base, method="exact-" + a.method, secs=r["total_s"], **r, **label_agreement(spec, w, X, y))
            res["model"] = w["A"].tolist()
            with open(a.out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(ds, a.k, a.min_frac, seed, a.method, res["errors"], res["feasible"], f"{res['secs']:.1f}s", flush=True)
            continue
        # (a) unconstrained CP 2019 objective
        t0 = time.time()
        th, _ = TR.fit(spec, X, None, seed=seed, epochs=a.epochs, lr=0.1, param="logit",
                       init="prototype", item_scale=0.3)
        w, _, _ = TR.round_t1(spec, th, X, None)
        w, cur, _ = TR.polish(spec, w, X, None, time_limit=a.polish_time)
        sizes = T.covers(spec, w, X).sum(0)
        errs = float(T.discrete_errors(spec, w, X, None).sum())
        res = dict(base, method="exact-unconstrained", errors=errs, loss=cur, secs=time.time() - t0,
                   cluster_sizes=sizes.tolist(), feasible=bool((sizes >= s).all()),
                   n_items=w["A"].sum(1).tolist(), **label_agreement(spec, w, X, y))
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")
        # (b) Lagrangian min-size
        r, w = XT.solve_cc_minsize(spec, X, s, seed=seed, epochs=a.epochs, polish_time=a.polish_time)
        res = dict(base, method="exact-lagrangian", secs=r["total_s"], **r, **label_agreement(spec, w, X, y))
        res["model"] = w["A"].tolist()
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(ds, a.k, a.min_frac, seed, res["errors"], res["feasible"], f"{res['secs']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
