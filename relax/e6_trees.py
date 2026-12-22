#!/usr/bin/env python3
"""E6: itemset (pattern) decision trees against optimal classic trees, omegaps 10-fold CV split.

Methods (one call = one dataset x method, all folds; one JSON line per fold):
  pdt2-grad / pdt3-grad   itemset tree of depth 2 / 3: exact relaxation + T1 + polish,
                          best of 5 seeds by TRAINING error (prototype init, 1000 epochs)
  (exact itemset trees on the same split: omegaps HiGHS --cv-folds, hpc/e56_exact.sbatch)
  dl85-d2/d3/d4           DL8.5 (pydl8.5), optimal single-feature tree of depth 2/3/4, 600 s
  dl85-d2-pairs           DL8.5 depth 2 over items + pair conjunctions (support >= 10% of the
                          training fold, at most 2000 by support): an itemset tree whose node tests
                          are restricted to mined itemsets of size <= 2
  cart2/3/4               CART (scikit-learn)
Reports train / test accuracy, #internal nodes, #literals in node tests, fit time.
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
from omegaps_relax import tasks as T  # noqa: E402
from run_relax import run_one  # noqa: E402


def pdt_grad(depth, seeds=5):
    def f(Xtr, ytr, Xte, yte):
        best = None
        for s in range(seeds):
            out, spec, _, w = run_one(Xtr, ytr, "pdt", depth=depth, method="exact", seed=s, epochs=1000,
                                      lr=0.1, param="logit", init="prototype", item_scale=0.3, threads=1)
            if best is None or out["polished_loss"] < best[0]:
                best = (out["polished_loss"], spec, w)
        _, spec, w = best
        f.last = (spec, w)
        tr = 1 - T.discrete_loss(spec, w, Xtr, ytr) / len(ytr)
        te = 1 - T.discrete_loss(spec, w, Xte, yte) / len(yte)
        return tr, te, dict(n_internal=spec.k, n_literals=int(w["A"].sum()),
                            items_per_test=w["A"].sum(1).tolist())
    return f


def pdt_grb(depth, time_limit=600, threads=1):
    g = pdt_grad(depth)

    def f(Xtr, ytr, Xte, yte):
        from omegaps_relax import mip_grb as G
        g(Xtr, ytr, Xte, yte)
        spec, w0 = g.last
        res = G.solve(spec, Xtr, ytr, time_limit=time_limit, threads=threads, warm=w0)
        w = res["w"] if res["w"] is not None else w0
        tr = 1 - T.discrete_loss(spec, w, Xtr, ytr) / len(ytr)
        te = 1 - T.discrete_loss(spec, w, Xte, yte) / len(yte)
        return tr, te, dict(n_internal=spec.k, n_literals=int(w["A"].sum()), mip_gap=res.get("gap"),
                            mip_bound=res.get("bound"), proved_optimal=res.get("proved_optimal"))
    return f


def _tree_size_sklearn(clf):
    t = clf.tree_
    return dict(n_internal=int((t.children_left != -1).sum()), n_literals=int((t.children_left != -1).sum()))


def cart(depth):
    def f(Xtr, ytr, Xte, yte):
        from sklearn.tree import DecisionTreeClassifier
        clf = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xtr, ytr)
        return clf.score(Xtr, ytr), clf.score(Xte, yte), _tree_size_sklearn(clf)
    return f


def _count_dl85(tree, lits=1):
    if tree is None or "value" in tree:
        return 0, 0
    a = _count_dl85(tree.get("left"), lits)
    b = _count_dl85(tree.get("right"), lits)
    return 1 + a[0] + b[0], 0


def pair_features(Xtr, min_frac=0.1, cap=2000):
    n, m = Xtr.shape
    Xf = Xtr.astype(np.float32)
    co = Xf.T @ Xf
    iu = np.triu_indices(m, 1)
    sup = co[iu]
    keep = np.flatnonzero(sup >= min_frac * n)
    keep = keep[np.argsort(-sup[keep], kind="stable")][:cap]
    pairs = np.stack([iu[0][keep], iu[1][keep]], 1)
    return pairs


def augment(X, pairs):
    if len(pairs) == 0:
        return X
    return np.concatenate([X, (X[:, pairs[:, 0]] & X[:, pairs[:, 1]])], 1)


def dl85(depth, pairs=False, time_limit=600):
    def f(Xtr, ytr, Xte, yte):
        from pydl85 import DL85Classifier
        P = pair_features(Xtr) if pairs else np.zeros((0, 2), int)
        Atr, Ate = augment(Xtr, P), augment(Xte, P)
        clf = DL85Classifier(max_depth=depth, min_sup=1, time_limit=time_limit)
        clf.fit(Atr, ytr)
        tr = float((np.asarray(clf.predict(Atr)) == ytr).mean())
        te = float((np.asarray(clf.predict(Ate)) == yte).mean())
        n_int = _count_dl85(clf.tree_)[0] if getattr(clf, "tree_", None) else None
        # literals: a pair feature counts as 2 items
        lits = None
        if getattr(clf, "tree_", None):
            def walk(t):
                if t is None or "value" in t:
                    return 0
                feat = t["feat"]
                return (1 if feat < Xtr.shape[1] else 2) + walk(t.get("left")) + walk(t.get("right"))
            lits = walk(clf.tree_)
        return tr, te, dict(n_internal=n_int, n_literals=lits, n_features=int(Atr.shape[1]),
                            timeout=bool(getattr(clf, "timeout_", False)))
    return f


METHODS = {"pdt2-grad": pdt_grad(2), "pdt3-grad": pdt_grad(3), "pdt2-grb": pdt_grb(2),  # pdt2-grb: unused (license)
           "dl85-d2": dl85(2), "dl85-d3": dl85(3), "dl85-d4": dl85(4), "dl85-d2-pairs": dl85(2, True),
           "cart2": cart(2), "cart3": cart(3), "cart4": cart(4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--only-fold", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    X, y = D.load_dat(a.data)
    ds = os.path.splitext(os.path.basename(a.data))[0]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["dataset"], r["method"], r["fold"]))
    folds = D.stratified_folds(y, a.folds, D.CV_SEED)
    for i in range(a.folds):
        if (a.only_fold is not None and i != a.only_fold) or (ds, a.method, i) in done:
            continue
        Xtr, ytr, Xte, yte = D.train_test(X, y, folds, i)
        row = dict(dataset=ds, method=a.method, fold=i)
        t0 = time.time()
        try:
            tr, te, size = METHODS[a.method](Xtr, ytr, Xte, yte)
            row.update(train_acc=float(tr), test_acc=float(te), fit_s=time.time() - t0, **size)
        except Exception as e:
            row.update(error=repr(e)[:500], fit_s=time.time() - t0)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
