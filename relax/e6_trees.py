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
  dl85-d2-mined3          follow-up: DL8.5 depth 2 over items + itemsets of 2-3 items (support >= 10 %,
                          top 2000 by information gain)
  dl85-d2-grad / -d3-grad follow-up (hybrid): DL8.5 over items + the itemsets learned by the gradient
                          circuits on the training fold (pdt2, pdt3, cl, rl; 5 seeds each)
  dl85-d2-grad-pairs      the same plus the item pairs of dl85-d2-pairs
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


def itemset_features(X, sets):
    """One Boolean column per itemset: all its items present."""
    if not sets:
        return np.zeros((X.shape[0], 0), dtype=X.dtype)
    return np.stack([X[:, list(S)].all(1) for S in sets], 1).astype(X.dtype)


def mined_itemsets(Xtr, ytr, max_len=3, min_frac=0.1, cap=2000):
    """Itemsets of 2..max_len items with support >= min_frac (level-wise, Apriori pruning),
    ranked by information gain on the training labels, at most `cap`."""
    n, m = Xtr.shape
    Xb = Xtr.astype(bool)
    level = [(j,) for j in range(m) if Xb[:, j].sum() >= min_frac * n]
    freq1 = set(level)
    out = []
    for L in range(2, max_len + 1):
        cand = set()
        for S in level:
            for (j,) in freq1:
                if j > S[-1]:
                    T_ = S + (j,)
                    if all(T_[:i] + T_[i + 1:] in set(level) or len(T_) == 2 for i in range(len(T_))):
                        cand.add(T_)
        level = [S for S in sorted(cand) if Xb[:, list(S)].all(1).sum() >= min_frac * n]
        if len(level) > 20000:  # keep the level-wise search bounded on dense data
            level = level[:20000]
        out += level
    if not out:
        return []

    def H(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    base = H(ytr.mean())
    gains = []
    for S in out:
        f = Xb[:, list(S)].all(1)
        q = f.mean()
        g = base - (q * H(ytr[f].mean() if f.any() else 0.5) + (1 - q) * H(ytr[~f].mean() if (~f).any() else 0.5))
        gains.append(g)
    order = np.argsort(-np.asarray(gains), kind="stable")[:cap]
    return [out[i] for i in order]


def grad_itemsets(Xtr, ytr, seeds=5):
    """Itemsets learned by the gradient circuits on this training fold: every non-empty pattern of
    pdt depth 2 and 3, cl and rl (k = 5) over `seeds` seeds, deduplicated."""
    sets = set()
    for task, kw in (("pdt", dict(depth=2)), ("pdt", dict(depth=3)), ("cl", dict(k=5)), ("rl", dict(k=5))):
        for s in range(seeds):
            _, spec, _, w = run_one(Xtr, ytr, task, method="exact", seed=s, epochs=1000, lr=0.1,
                                    param="logit", init="prototype", item_scale=0.3, threads=1, **kw)
            for row in w["A"]:
                S = tuple(np.flatnonzero(row).tolist())
                if len(S) >= 1:
                    sets.add(S)
    return sorted(sets)


def dl85_sets(depth, source, with_pairs=False, time_limit=600):
    """DL8.5 over the items plus extra itemset features from `source` ('mined3' or 'grad')."""
    def f(Xtr, ytr, Xte, yte):
        from pydl85 import DL85Classifier
        t0 = time.time()
        sets = mined_itemsets(Xtr, ytr) if source == "mined3" else grad_itemsets(Xtr, ytr)
        sets = [S for S in sets if len(S) >= 2]  # single items are already features
        if with_pairs:
            P = pair_features(Xtr)
            sets = sorted(set(sets) | {tuple(p) for p in P.tolist()})
        mine_s = time.time() - t0
        Atr = np.concatenate([Xtr, itemset_features(Xtr, sets)], 1)
        Ate = np.concatenate([Xte, itemset_features(Xte, sets)], 1)
        clf = DL85Classifier(max_depth=depth, min_sup=1, time_limit=time_limit)
        clf.fit(Atr, ytr)
        tr = float((np.asarray(clf.predict(Atr)) == ytr).mean())
        te = float((np.asarray(clf.predict(Ate)) == yte).mean())
        n_int, lits, used = None, None, []
        if getattr(clf, "tree_", None):
            n_int = _count_dl85(clf.tree_)[0]

            def walk(t):
                if t is None or "value" in t:
                    return 0
                feat = t["feat"]
                size = 1 if feat < Xtr.shape[1] else len(sets[feat - Xtr.shape[1]])
                used.append(int(feat >= Xtr.shape[1]))
                return size + walk(t.get("left")) + walk(t.get("right"))
            lits = walk(clf.tree_)
        return tr, te, dict(n_internal=n_int, n_literals=lits, n_features=int(Atr.shape[1]),
                            n_itemset_features=len(sets), itemset_tests=int(sum(used)), mine_s=mine_s,
                            timeout=bool(getattr(clf, "timeout_", False)))
    return f


METHODS = {"pdt2-grad": pdt_grad(2), "pdt3-grad": pdt_grad(3), "pdt2-grb": pdt_grb(2),  # pdt2-grb: unused (license)
           "dl85-d2": dl85(2), "dl85-d3": dl85(3), "dl85-d4": dl85(4), "dl85-d2-pairs": dl85(2, True),
           "cart2": cart(2), "cart3": cart(3), "cart4": cart(4),
           # follow-up (E6b): DL8.5 over mined or gradient-learned itemsets
           "dl85-d2-mined3": dl85_sets(2, "mined3"), "dl85-d2-grad": dl85_sets(2, "grad"),
           "dl85-d3-grad": dl85_sets(3, "grad"), "dl85-d2-grad-pairs": dl85_sets(2, "grad", True)}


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
