#!/usr/bin/env python3
"""E6d: the experiments the positioning note calls for (learned tests for optimal trees).

Same omegaps 10-fold CV split as E6/E6b/E6c; G = the E6c gradient itemsets of each fold
(results/e6c/<ds>_sets.jsonl: patterns of pdt2, pdt3, cl, rl over 5 seeds, >= 2 items, covering >= 1 row).

Stage `circ` (one task per dataset): per fold, the k = 5 concept-learning and rule-list circuits,
itemset (hard) and alpha-gate (soft), 5 seeds each (exact relaxation, T1, polish), with their training
errors, patterns and thresholds -> results/e6d/<ds>_circ.jsonl.

Stage `trees` (one task per dataset x config group), one JSON line per (fold, config):
  1. FRINGE (Pagallo & Haussler 1990): new feature = (parent test = branch) AND (grandparent test = branch)
     for every positive leaf at depth >= 2, repeated until nothing new, 10 rounds, or |G| new features.
       fringe-dl85   proposer DL8.5 depth 3, final tree DL8.5 depth 3
       fringe-cart   proposer CART (fully grown), final tree DL8.5 depth 3
       fringe-orig   the original: CART proposer and CART final tree (fully grown)
  2. mmrfs         Cheng et al. 2007: support theta* from the information-gain bound IG_ub(theta) >= IG0
                   (IG0 = half the best single item's gain, theta* clipped to [1 %, 10 %]), 2-3 itemsets at
                   theta*, then MMRFS (relevance - redundancy, coverage delta = 3), cut at |G|; DL8.5 depth 3
  3. items-d5, grad-d5      DL8.5 depth 5 over items / items + G' (G' = G + the hard circuits' patterns), with
                            the guarantee check: tree training errors <= best hard k = 5 circuit's
  4. mofn-d3, grad-mofn-d3  DL8.5 depth 3 over items + M / items + G' + M, M = the alpha-gates of the soft circuits
                            as Boolean columns (count of selected items >= alpha), deduplicated
     grad-mofn-d5-ub        depth 5 over items + G' + M, upper bound = best of all circuits (guarantee for
                            alpha-gate circuits)
  5. items-d3-ms{5,10}, grad-d3-ms{5,10}  minimum leaf support 5 / 10 (E6b used 1)
  6. items-d4, grad-d4, grad-d4-ub, grad-d5-ub  the circuit's training error as an upper bound
                            (max_error = best circuit errors + 1, exclusive): pydl85 exposes no
                            per-subproblem lower bounds, so this is the part of McTavish et al.'s
                            guessing that can be done without changing the solver
  7. grad-d4-dedup          items + G' with columns of identical training cover removed (the part of
                            "teach the solver implications" that can be done outside it); every tree
                            also reports `redundant_tests`: tests whose value is implied by an ancestor
                            (a subset of a composite on its yes branch, a superset of one on its no branch)

  python relax/e6d_positioning.py circ  --data data/cp4im/hepa.dat --out results/e6d/hepa_circ.jsonl
  python relax/e6d_positioning.py trees --data data/cp4im/hepa.dat --configs fringe-dl85,mmrfs \
      --sets results/e6c/hepa_sets.jsonl --circ results/e6d/hepa_circ.jsonl --out results/e6d/hepa_g0.jsonl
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

import e6c_controls as C  # noqa: E402
from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from run_relax import run_one  # noqa: E402

OPT = dict(method="exact", epochs=1000, lr=0.1, param="logit", init="prototype", item_scale=0.3, threads=1)
GROUPS = {"g0": "fringe-dl85,fringe-cart,fringe-orig,mmrfs",
          "g1": "items-d3-ms5,items-d3-ms10,grad-d3-ms5,grad-d3-ms10",
          "g2": "mofn-d3,grad-mofn-d3",
          "g3": "items-d4", "g4": "grad-d4", "g5": "grad-d4-ub", "g6": "grad-d4-dedup",
          "g7": "items-d5", "g8": "grad-d5", "g9": "grad-d5-ub", "g10": "grad-mofn-d5-ub"}


# ------------------------------------------------------------------ columns
class Cols:
    """Boolean columns over the training and test rows, each with its literal count and, when it is a
    plain itemset, its item set (for the implication check)."""

    def __init__(self, Xtr, Xte):
        m = Xtr.shape[1]
        self.tr = [Xtr[:, j].astype(bool) for j in range(m)]
        self.te = [Xte[:, j].astype(bool) for j in range(m)]
        self.size = [1] * m
        self.items = [frozenset([j]) for j in range(m)]
        self.kind = ["item"] * m

    def add(self, ctr, cte, size, items=None, kind="set"):
        self.tr.append(np.asarray(ctr, bool))
        self.te.append(np.asarray(cte, bool))
        self.size.append(int(size))
        self.items.append(items)
        self.kind.append(kind)

    def add_sets(self, Xtr, Xte, sets, kind="set"):
        for S in sets:
            S = list(S)
            self.add(Xtr[:, S].all(1), Xte[:, S].all(1), len(S), frozenset(S), kind)

    def matrices(self):
        return (np.stack(self.tr, 1).astype(np.uint8), np.stack(self.te, 1).astype(np.uint8))

    def dedup(self):
        """Keep the first column of every distinct training cover (items come first)."""
        seen, keep = set(), []
        for i, c in enumerate(self.tr):
            key = np.packbits(c).tobytes()
            if key not in seen:
                seen.add(key)
                keep.append(i)
        out = Cols.__new__(Cols)
        for a in ("tr", "te", "size", "items", "kind"):
            setattr(out, a, [getattr(self, a)[i] for i in keep])
        return out, len(self.tr) - len(keep)


def tree_stats(tree, cols, m):
    """Internal nodes, literals in node tests, composite-column tests, tests implied by an ancestor."""
    st = dict(n_internal=0, n_literals=0, itemset_tests=0, mofn_tests=0, fringe_tests=0, redundant_tests=0)

    def walk(t, path):
        if t is None or "value" in t:
            return
        f = t["feat"]
        st["n_internal"] += 1
        st["n_literals"] += cols.size[f]
        k = cols.kind[f]
        st["itemset_tests"] += k == "set"
        st["mofn_tests"] += k == "mofn"
        st["fringe_tests"] += k == "fringe"
        S = cols.items[f]
        if S is not None:
            for T_, yes in path:
                if T_ is not None and ((yes and S <= T_) or ((not yes) and T_ <= S)):
                    st["redundant_tests"] += 1
                    break
        walk(t.get("left"), path + [(S, True)])     # left = feature value 1
        walk(t.get("right"), path + [(S, False)])
    walk(tree, [])
    return st


def leaves_with_paths(tree):
    """(leaf value, [(feat, branch), ...] from the root) for a pydl85 tree; branch 1 = left."""
    out = []

    def walk(t, path):
        if "value" in t:
            out.append((t["value"], path))
            return
        walk(t["left"], path + [(t["feat"], 1)])
        walk(t["right"], path + [(t["feat"], 0)])
    walk(tree, [])
    return out


def cart_leaves_with_paths(clf):
    t = clf.tree_
    out = []

    def walk(i, path):
        if t.children_left[i] == -1:
            out.append((int(np.argmax(t.value[i][0]) == 1) if len(clf.classes_) == 2 else int(clf.classes_[np.argmax(t.value[i][0])]), path))
            return
        f = t.feature[i]
        # sklearn: left = (x <= 0.5) = value 0
        walk(t.children_left[i], path + [(f, 0)])
        walk(t.children_right[i], path + [(f, 1)])
    walk(0, [])
    return out


def fit_dl85(cols, ytr, yte, depth, time_limit, min_sup=1, max_error=0):
    from pydl85 import DL85Classifier
    Atr, Ate = cols.matrices()
    t0 = time.time()
    clf = DL85Classifier(max_depth=depth, min_sup=min_sup, time_limit=time_limit, max_error=max_error)
    clf.fit(Atr, ytr)
    row = dict(n_features=int(Atr.shape[1]), fit_s=time.time() - t0, timeout=bool(clf.timeout_),
               lattice_size=int(clf.lattice_size_), solver_s=float(clf.runtime_))
    if clf.tree_ is None:
        row.update(found=False, train_acc=None, test_acc=None, train_err=None)
        return row, None
    ptr = np.asarray(clf.predict(Atr))
    row.update(found=True, train_acc=float((ptr == ytr).mean()), test_acc=float((np.asarray(clf.predict(Ate)) == yte).mean()),
               train_err=int((ptr != ytr).sum()))
    row.update(tree_stats(clf.tree_, cols, None))
    return row, clf.tree_


# ------------------------------------------------------------------ FRINGE
def fringe(Xtr, ytr, Xte, yte, budget, proposer, final, time_limit, rounds=10):
    from sklearn.tree import DecisionTreeClassifier
    cols = Cols(Xtr, Xte)
    keys = {np.packbits(c).tobytes() for c in cols.tr}
    added, hist = 0, []
    for r in range(rounds):
        if proposer == "dl85":
            from pydl85 import DL85Classifier
            Atr, _ = cols.matrices()
            clf = DL85Classifier(max_depth=3, min_sup=1, time_limit=time_limit).fit(Atr, ytr)
            leaves = leaves_with_paths(clf.tree_) if clf.tree_ else []
        else:
            Atr, _ = cols.matrices()
            clf = DecisionTreeClassifier(random_state=0).fit(Atr, ytr)
            leaves = cart_leaves_with_paths(clf)
        new = 0
        for val, path in leaves:
            if val != 1 or len(path) < 2 or added >= budget:
                continue
            (fg, bg), (fp, bp) = path[-2], path[-1]
            ctr = (cols.tr[fp] == bool(bp)) & (cols.tr[fg] == bool(bg))
            key = np.packbits(ctr).tobytes()
            if key in keys or not ctr.any():
                continue
            cte = (cols.te[fp] == bool(bp)) & (cols.te[fg] == bool(bg))
            S = None
            if bp and bg and cols.items[fp] is not None and cols.items[fg] is not None:
                S = cols.items[fp] | cols.items[fg]  # a plain conjunction of items
            cols.add(ctr, cte, cols.size[fp] + cols.size[fg], S, "fringe")
            keys.add(key)
            added += 1
            new += 1
        hist.append(new)
        if new == 0 or added >= budget:
            break
    if final == "dl85":
        row, _ = fit_dl85(cols, ytr, yte, 3, time_limit)
    else:
        Atr, Ate = cols.matrices()
        clf = DecisionTreeClassifier(random_state=0).fit(Atr, ytr)
        t = clf.tree_
        internal = np.flatnonzero(t.children_left != -1)
        row = dict(n_features=int(Atr.shape[1]), train_acc=float(clf.score(Atr, ytr)), test_acc=float(clf.score(Ate, yte)),
                   train_err=int((clf.predict(Atr) != ytr).sum()), n_internal=int(len(internal)),
                   n_literals=int(sum(cols.size[t.feature[i]] for i in internal)),
                   fringe_tests=int(sum(cols.kind[t.feature[i]] == "fringe" for i in internal)),
                   depth=int(clf.get_depth()), found=True)
    row.update(n_sets=added, fringe_rounds=len(hist), fringe_new_per_round=hist)
    return row


# ------------------------------------------------------------------ MMRFS
def H(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def ig_upper_bound(theta, p):
    """Cheng et al. 2007: the largest information gain of a pattern of support theta (class prior p):
    the pattern covers only one class."""
    best = H(p)
    cands = []
    if theta <= p:
        cands.append((1 - theta) * H((p - theta) / max(1 - theta, 1e-12)))
    if theta <= 1 - p:
        cands.append((1 - theta) * H(p / max(1 - theta, 1e-12)))
    return best - min(cands) if cands else 0.0


def mmrfs_sets(Xtr, ytr, budget, delta=3, pool=2000):
    n, m = Xtr.shape
    p = float(ytr.mean())
    item_gain = []
    for j in range(m):
        f = Xtr[:, j].astype(bool)
        q = f.mean()
        if 0 < q < 1:
            item_gain.append(H(p) - (q * H(ytr[f].mean()) + (1 - q) * H(ytr[~f].mean())))
    ig0 = 0.5 * max(item_gain) if item_gain else 0.0
    grid = np.linspace(0.001, 0.5, 500)
    ok = [t for t in grid if ig_upper_bound(t, p) >= ig0]
    theta = float(np.clip(min(ok) if ok else 0.1, 0.01, 0.10))
    cand = C.mine_ig(Xtr, ytr, min_frac=theta, cap=pool)
    if not cand or budget == 0:
        return [], dict(theta=theta, ig0=ig0, pool=len(cand))
    F = np.stack([Xtr[:, list(S)].all(1) for S in cand], 1)
    q = F.mean(0)
    pos = (F & (ytr[:, None] == 1)).sum(0)
    tot = F.sum(0)
    rel = H(p) - (q * H(pos / np.maximum(tot, 1)) + (1 - q) * H((ytr.sum() - pos) / np.maximum(n - tot, 1)))
    maj = (pos * 2 >= tot).astype(int)
    correct = F & (ytr[:, None] == maj[None, :])
    cover = np.zeros(n, int)
    chosen = []
    red = np.zeros(len(cand))
    alive = np.ones(len(cand), bool)
    Ff = F.astype(np.float32)
    while len(chosen) < budget and alive.any() and (cover < delta).any():
        g = np.where(alive, rel - red, -np.inf)
        a = int(np.argmax(g))
        alive[a] = False
        if not (correct[:, a] & (cover < delta)).any():
            continue
        chosen.append(a)
        cover += correct[:, a]
        inter = Ff[:, a] @ Ff / n
        jac = inter / np.maximum(q[a] + q - inter, 1e-12)
        red = np.maximum(red, jac * np.minimum(rel[a], rel))
    return [cand[i] for i in chosen], dict(theta=theta, ig0=float(ig0), pool=len(cand))


# ------------------------------------------------------------------ circuits
def circuits(Xtr, ytr, seeds=5):
    out = []
    for task in ("cl", "rl"):
        for soft in (False, True):
            for s in range(seeds):
                t0 = time.time()
                _, spec, _, w = run_one(Xtr, ytr, task, k=5, soft=soft, seed=s, **OPT)
                Cv = T.covers(spec, w, Xtr)
                if task == "cl":
                    act = (w["S"] == 1) & Cv.any(0)
                else:
                    first = np.where(Cv.any(1), Cv.argmax(1), spec.k)
                    act = np.isin(np.arange(spec.k), first)
                pats = [dict(items=np.flatnonzero(w["A"][t]).tolist(), alpha=int(w["alpha"][t]) if soft else None,
                             active=bool(act[t])) for t in range(spec.k)]
                out.append(dict(task=task, soft=soft, seed=s, train_err=int(T.discrete_loss(spec, w, Xtr, ytr)),
                                patterns=pats, secs=time.time() - t0))
    return out


def mofn_columns(cols, Xtr, Xte, circ):
    seen = {np.packbits(c).tobytes() for c in cols.tr}
    n_add = 0
    for c in circ:
        if not c["soft"]:
            continue
        for p in c["patterns"]:
            S, a = p["items"], p["alpha"]
            if not S or a is None or a < 1 or a > len(S):
                continue
            ctr = Xtr[:, S].sum(1) >= a
            key = np.packbits(ctr).tobytes()
            if key in seen or not ctr.any() or ctr.all():
                continue
            seen.add(key)
            kind = "set" if a == len(S) else "mofn"
            cols.add(ctr, Xte[:, S].sum(1) >= a, len(S), frozenset(S) if a == len(S) else None, kind)
            n_add += 1
    return n_add


def hard_sets(circ, Xtr):
    out = set()
    for c in circ:
        if c["soft"]:
            continue
        for p in c["patterns"]:
            S = tuple(p["items"])
            if len(S) >= 2 and Xtr[:, list(S)].all(1).any():
                out.add(S)
    return out


# ------------------------------------------------------------------ main
def run_config(cfg, Xtr, ytr, Xte, yte, G, circ, tl3, tl45):
    cols = Cols(Xtr, Xte)
    best_hard = min(c["train_err"] for c in circ if not c["soft"]) if circ else None
    best_all = min(c["train_err"] for c in circ) if circ else None
    extra = dict(best_hard_circuit_err=best_hard, best_circuit_err=best_all)
    if cfg in ("fringe-dl85", "fringe-cart", "fringe-orig"):
        prop, fin = {"fringe-dl85": ("dl85", "dl85"), "fringe-cart": ("cart", "dl85"), "fringe-orig": ("cart", "cart")}[cfg]
        return dict(fringe(Xtr, ytr, Xte, yte, len(G), prop, fin, tl3), budget=len(G))
    if cfg == "mmrfs":
        sets, info = mmrfs_sets(Xtr, ytr, len(G))
        cols.add_sets(Xtr, Xte, sets)
        row, _ = fit_dl85(cols, ytr, yte, 3, tl3)
        return dict(row, n_sets=len(sets), budget=len(G), **info)
    Gp = sorted(set(G) | hard_sets(circ, Xtr)) if circ is not None else G
    if cfg.startswith("items-d3-ms") or cfg.startswith("grad-d3-ms"):
        ms = int(cfg.rsplit("ms", 1)[1])
        if cfg.startswith("grad"):
            cols.add_sets(Xtr, Xte, G)
        row, _ = fit_dl85(cols, ytr, yte, 3, tl3, min_sup=ms)
        return dict(row, min_sup=ms, n_sets=len(G) if cfg.startswith("grad") else 0)
    if cfg in ("mofn-d3", "grad-mofn-d3", "grad-mofn-d5-ub"):
        if cfg != "mofn-d3":
            cols.add_sets(Xtr, Xte, Gp)
        n_m = mofn_columns(cols, Xtr, Xte, circ)
        depth = 5 if cfg.endswith("d5-ub") else 3
        ub = best_all + 1 if cfg.endswith("-ub") else 0
        row, _ = fit_dl85(cols, ytr, yte, depth, tl3 if depth == 3 else tl45, max_error=ub)
        return dict(row, n_mofn=n_m, n_sets=len(Gp) if cfg != "mofn-d3" else 0, max_error=ub, **extra)
    depth = int(cfg.split("-d")[1][0])
    if cfg.startswith("grad"):
        cols.add_sets(Xtr, Xte, Gp)
    n_dup = None
    if cfg.endswith("-dedup"):
        cols, n_dup = cols.dedup()
    ub = best_hard + 1 if cfg.endswith("-ub") else 0
    row, _ = fit_dl85(cols, ytr, yte, depth, tl45, max_error=ub)
    return dict(row, n_sets=len(Gp) if cfg.startswith("grad") else 0, max_error=ub, removed_duplicates=n_dup, **extra)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["circ", "trees"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets")
    ap.add_argument("--circ")
    ap.add_argument("--configs", help="comma list, or a group name " + ", ".join(GROUPS))
    ap.add_argument("--tl3", type=int, default=600)
    ap.add_argument("--tl45", type=int, default=1800)
    ap.add_argument("--only-fold", type=int)
    a = ap.parse_args()
    torch.set_num_threads(1)
    X, y = D.load_source(a.data)  # fold-wise binarisation when a raw table exists (audit A3)
    ds = os.path.splitext(os.path.basename(a.data))[0]
    folds = D.stratified_folds(y, 10, D.CV_SEED)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["fold"], r.get("config")))
    if a.stage == "circ":
        for i in range(10):
            if (a.only_fold is not None and i != a.only_fold) or (i, None) in done:
                continue
            Xtr, ytr, _, _ = D.train_test(X, y, folds, i)
            row = dict(dataset=ds, fold=i, circuits=circuits(Xtr, ytr))
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(ds, i, [c["train_err"] for c in row["circuits"]], flush=True)
        return
    cfgs = GROUPS.get(a.configs, a.configs).split(",")
    sets = {r["fold"]: r for r in map(json.loads, open(a.sets))}
    circ = {r["fold"]: r["circuits"] for r in map(json.loads, open(a.circ))} if a.circ and os.path.exists(a.circ) else {}
    for i in range(10):
        if a.only_fold is not None and i != a.only_fold:
            continue
        Xtr, ytr, Xte, yte = D.train_test(X, y, folds, i)
        G = [tuple(S) for S in sets[i]["grad"] if len(S) >= 2]
        G = [S for S in G if Xtr[:, list(S)].all(1).any()]
        for cfg in cfgs:
            if (i, cfg) in done:
                continue
            row = dict(dataset=ds, fold=i, config=cfg)
            t0 = time.time()
            try:
                row.update(run_config(cfg, Xtr, ytr, Xte, yte, G, circ.get(i), a.tl3, a.tl45))
            except Exception as e:  # keep going; the error is in the row
                import traceback
                row["error"] = repr(e)[:300]
                row["trace"] = traceback.format_exc()[-1200:]
            row["total_s"] = time.time() - t0
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "trace"}), flush=True)


if __name__ == "__main__":
    main()
