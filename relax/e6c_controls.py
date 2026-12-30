#!/usr/bin/env python3
"""E6c: controls for the hybrid trees of E6b (DL8.5 depth 3 over items + gradient-learned itemsets).

Question: is the gain of E6b due to the *gradient* itemsets, or would any conjunctive candidates do?
Per CV fold (the omegaps 10-fold split), with G = the gradient itemsets of E6b (>= 2 items, covering at
least one training row), DL8.5 depth 3 is run over the items plus:
  grad          G                                                       (= E6b dl85-d3-grad)
  ig3-topG      the |G| mined 2-3 itemsets with the highest information gain, support >= 3 %
  ig10-topG     the same with support >= 10 %  (the E6b `mined3` miner, cut to |G|)
  random-G      |G| random itemsets with the same sizes as G, each covering >= 1 training row
  mined3-all    all mined 2-3 itemsets, support >= 10 %, top 2000 by information gain (E6b's d2 control at d3)
  items         no extra feature (= E6 dl85-d3, sanity check)
One JSON line per (dataset, fold, config) in --out; the itemsets of every fold go to --sets (kept so that
trees can be rebuilt and inspected without rerunning the gradient stage).

Usage (from the repository root):
  python relax/e6c_controls.py --data data/cp4im/ttt.dat --out results/e6c/ttt.jsonl --sets results/e6c/ttt_sets.jsonl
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

import e6_trees as E  # noqa: E402
from omegaps_relax import data as D  # noqa: E402

CONFIGS = ["items", "grad", "ig3-topG", "ig10-topG", "random-G", "mined3-all"]


def mine_ig(Xtr, ytr, min_frac=0.1, cap=2000, level_cap=20000):
    """Same output as e6_trees.mined_itemsets (2-3 items, support >= min_frac, Apriori pruning,
    <= level_cap itemsets per level in sorted order, ranked by information gain, stable), but with
    supports from matrix products, so that a 3 % threshold stays fast on spli and mush."""
    n, m = Xtr.shape
    Xf = Xtr.astype(np.float32)
    yf = ytr.astype(np.float32)
    thr = min_frac * n
    freq1 = [int(j) for j in np.flatnonzero(Xf.sum(0) >= thr)]
    C = Xf.T @ Xf
    Cp = Xf.T @ (Xf * yf[:, None])
    pairs = [(a, b) for a in freq1 for b in freq1 if b > a and C[a, b] >= thr][:level_cap]
    sup = [(float(C[a, b]), float(Cp[a, b])) for a, b in pairs]
    pairset = set(pairs)
    f1 = np.asarray(freq1)
    trip, tsup = [], []
    for a, b in pairs:
        cs = [int(c) for c in f1[f1 > b] if (a, c) in pairset and (b, c) in pairset]
        if not cs:
            continue
        col = Xf[:, a] * Xf[:, b]
        q = col @ Xf[:, cs]
        qp = (col * yf) @ Xf[:, cs]
        for c, s, sp in zip(cs, q, qp):
            if s >= thr:
                trip.append((a, b, c))
                tsup.append((float(s), float(sp)))
    order = sorted(range(len(trip)), key=lambda t: trip[t])[:level_cap]
    out = pairs + [trip[t] for t in order]
    sup = sup + [tsup[t] for t in order]
    if not out:
        return []

    def H(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    P = float(yf.sum())
    q = np.array([s for s, _ in sup])
    qp = np.array([sp for _, sp in sup])
    left = np.where(q > 0, H(qp / np.maximum(q, 1)), 1.0)
    right = np.where(n - q > 0, H((P - qp) / np.maximum(n - q, 1)), 1.0)
    gain = H(P / n) - (q / n * left + (1 - q / n) * right)
    idx = np.argsort(-gain, kind="stable")[:cap]
    return [out[i] for i in idx]


def random_like(Xtr, G, rng, tries=1000):
    """|G| random itemsets with the sizes of G, each covering >= 1 training row: uniform with rejection,
    and, after `tries` rejections (long itemsets, e.g. 20+ items on audi, almost never cover a row), a
    uniform subset of a random training row with at least s items, which covers that row."""
    out = []
    lens = Xtr.sum(1)
    while len(out) < len(G):
        s = len(G[len(out)])
        for _ in range(tries):
            S = tuple(sorted(int(j) for j in rng.choice(Xtr.shape[1], s, replace=False)))
            if Xtr[:, list(S)].all(1).any():
                break
        else:
            rows = np.flatnonzero(lens >= s)
            r = int(rng.choice(rows))
            S = tuple(sorted(int(j) for j in rng.choice(np.flatnonzero(Xtr[r]), s, replace=False)))
        out.append(S)
    return out


def fit_dl85(Xtr, ytr, Xte, yte, sets, depth, time_limit):
    from pydl85 import DL85Classifier
    Atr = np.concatenate([Xtr, E.itemset_features(Xtr, sets)], 1)
    Ate = np.concatenate([Xte, E.itemset_features(Xte, sets)], 1)
    t0 = time.time()
    clf = DL85Classifier(max_depth=depth, min_sup=1, time_limit=time_limit)
    clf.fit(Atr, ytr)
    tr = float((np.asarray(clf.predict(Atr)) == ytr).mean())
    te = float((np.asarray(clf.predict(Ate)) == yte).mean())
    m = Xtr.shape[1]
    tree = getattr(clf, "tree_", None)
    used = []

    def walk(t):
        if t is None or "value" in t:
            return 0
        f = t["feat"]
        used.append(int(f >= m))
        return (1 if f < m else len(sets[f - m])) + walk(t.get("left")) + walk(t.get("right"))
    lits = walk(tree) if tree else None
    return dict(train_acc=tr, test_acc=te, n_internal=E._count_dl85(tree)[0] if tree else None,
                n_literals=lits, itemset_tests=int(sum(used)), n_features=int(Atr.shape[1]),
                fit_s=time.time() - t0, timeout=bool(getattr(clf, "timeout_", False)), tree=tree)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--time-limit", type=int, default=600)
    ap.add_argument("--only-fold", type=int)
    ap.add_argument("--configs", help="comma subset of " + ",".join(CONFIGS) + " (X6: items,grad,ig3-topG)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    X, y = D.load_source(a.data)  # fold-wise binarisation when a raw table exists (audit A3)
    ds = os.path.splitext(os.path.basename(a.data))[0]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["fold"], r["config"]))
    saved = {}
    if os.path.exists(a.sets):
        for line in open(a.sets):
            r = json.loads(line)
            saved[r["fold"]] = r
    folds = D.stratified_folds(y, 10, D.CV_SEED)
    configs = a.configs.split(",") if a.configs else CONFIGS
    for i in range(10):
        if a.only_fold is not None and i != a.only_fold:
            continue
        if all((i, c) in done for c in configs):
            continue
        Xtr, ytr, Xte, yte = D.train_test(X, y, folds, i)
        if i in saved:
            r = saved[i]
            G = [tuple(S) for S in r["grad"] if len(S) >= 2]
            G = [S for S in G if Xtr[:, list(S)].all(1).any()]
        else:
            t0 = time.time()
            G = [tuple(S) for S in E.grad_itemsets(Xtr, ytr) if len(S) >= 2]
            G = [S for S in G if Xtr[:, list(S)].all(1).any()]
            r = dict(fold=i, grad=[list(S) for S in G], grad_s=time.time() - t0)
            with open(a.sets, "a") as fh:
                fh.write(json.dumps(r) + "\n")
        g = len(G)
        rng = np.random.default_rng(1000 + i)
        make = {"items": lambda: [], "grad": lambda: G,
                "ig3-topG": lambda: mine_ig(Xtr, ytr, min_frac=0.03, cap=g) if g else [],
                "ig10-topG": lambda: mine_ig(Xtr, ytr, min_frac=0.10, cap=g) if g else [],
                "random-G": lambda: random_like(Xtr, G, rng),
                "mined3-all": lambda: mine_ig(Xtr, ytr, min_frac=0.10, cap=2000)}
        cand = {c: make[c]() for c in CONFIGS if c in configs}
        for c in configs:
            if (i, c) in done:
                continue
            row = dict(dataset=ds, fold=i, config=c, depth=a.depth, n_sets=len(cand[c]))
            try:
                row.update(fit_dl85(Xtr, ytr, Xte, yte, cand[c], a.depth, a.time_limit))
                row["sets"] = [list(S) for S in cand[c]]
            except Exception as e:  # keep going; the error is in the row
                row["error"] = repr(e)[:500]
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k not in ("tree", "sets")}), flush=True)


if __name__ == "__main__":
    main()
