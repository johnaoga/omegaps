"""Discrete search beyond the 1-flip polish, random starts, and model size (follow-up experiments).

polish_plus : 1-flip polish, then swap moves (drop one item and add another in the same pattern,
              a 2-flip that 1-flip descent cannot make when either flip alone is worse) and
              pattern permutations (rule order for rule lists, node order for trees), repeated
              until none improves. Every accepted move strictly lowers the discrete loss.
ils         : iterated local search: perturb one pattern (random kicks or a fresh prototype),
              polish_plus, keep the result if it is no worse. Anytime; returns the best model.
random_model: a random discrete model (baseline start for the "is the relaxation needed" study).
model_size  : #active patterns and #literals after removing patterns that never act on the data.
"""
from __future__ import annotations

import time

import numpy as np

from . import tasks as T
from . import train as TR


# ====================================================================== size
def model_size(spec, w, X):
    """Active patterns and literals (items of active patterns; an alpha-gate counts its items).
    cl: pattern selected (S=1) and covering a row; rl: rule that decides at least one row;
    pdt: every internal node (all are on some path). Rows = the data the model was fit on."""
    Cv = T.covers(spec, w, X)
    sizes = w["A"].sum(1)
    if spec.task == "cl":
        act = (w["S"] == 1) & Cv.any(0)
    elif spec.task == "rl":
        first = np.where(Cv.any(1), Cv.argmax(1), spec.k)
        act = np.isin(np.arange(spec.k), first)
    elif spec.task == "pdt":
        act = np.ones(spec.k, bool)
    else:
        act = Cv.any(0)
    return dict(n_patterns=int(act.sum()), n_literals=int(sizes[act].sum()),
                n_literals_all=int(sizes.sum()),
                alpha=(w["alpha"].tolist() if "alpha" in w else None),
                pattern_sizes=sizes.tolist())


# ====================================================================== random starts
def random_model(spec, X, y, rng, items=(1, 4)):
    """Each pattern selects a uniform number in [items] of uniformly random items; top-layer bits
    are fair coins; an alpha-gate gets a uniform threshold in 1..#items."""
    k, m = spec.k, spec.m
    A = np.zeros((k, m), dtype=np.int64)
    for t in range(k):
        s = rng.integers(items[0], items[1] + 1)
        A[t, rng.choice(m, size=min(s, m), replace=False)] = 1
    w = {"A": A}
    if spec.task == "cl":
        w["S"] = rng.integers(0, 2, size=k).astype(np.int64)
    elif spec.task == "rl":
        w["L"] = rng.integers(0, 2, size=k + 1).astype(np.int64)
    elif spec.task == "pdt":
        w["L"] = rng.integers(0, 2, size=1 << spec.depth).astype(np.int64)
    if spec.soft:
        w["alpha"] = np.array([rng.integers(1, max(1, A[t].sum()) + 1) for t in range(k)], dtype=np.int64)
    return w


# ====================================================================== moves
def _swap_errors(spec, w, X, y, t, chunk=4096):
    """Loss of every (drop i, add j) swap in pattern t. Returns (errs, pairs) or (None, None)."""
    a_t = w["A"][t].astype(bool)
    sel, uns = np.flatnonzero(a_t), np.flatnonzero(~a_t)
    if len(sel) == 0 or len(uns) == 0:
        return None, None
    Xb = X.astype(bool)
    Cv = T.covers(spec, w, X)
    pairs = np.array([(i, j) for i in sel for j in uns])
    out = np.empty(len(pairs))
    if not spec.soft:
        miss = (~Xb[:, sel]).sum(1)
    else:
        cnt = Xb[:, sel].sum(1)
    for s0 in range(0, len(pairs), chunk):
        P = pairs[s0:s0 + chunk]
        if not spec.soft:
            new = miss[:, None] - (~Xb[:, P[:, 0]]) + (~Xb[:, P[:, 1]])
            cand = new == 0
        else:
            new = cnt[:, None] - Xb[:, P[:, 0]] + Xb[:, P[:, 1]]
            cand = new >= w["alpha"][t]
        out[s0:s0 + chunk] = TR._errors_with_candidates(spec, w, Cv, t, cand, y)
    if spec.lam:
        out = out + spec.lam * w["A"].sum()
    return out, pairs


def swap_pass(spec, w, X, y, cur):
    improved = False
    for t in range(spec.k):
        errs, pairs = _swap_errors(spec, w, X, y, t)
        if errs is None:
            continue
        j = int(np.argmin(errs))
        if errs[j] < cur - 1e-9:
            i_, j_ = pairs[j]
            w["A"][t, i_] = 0
            w["A"][t, j_] = 1
            cur, improved = float(errs[j]), True
    return w, cur, improved


def permute_pass(spec, w, X, y, cur):
    """Swap two patterns (rl: with their labels or not; pdt: node tests). No-op for cl/cc."""
    if spec.task not in ("rl", "pdt"):
        return w, cur, False
    best = (cur, None)
    keys = ["A"] + (["alpha"] if spec.soft else [])
    for t in range(spec.k):
        for u in range(t + 1, spec.k):
            for with_label in ((False, True) if spec.task == "rl" else (False,)):
                w2 = {k_: v.copy() for k_, v in w.items()}
                for key in keys:
                    w2[key][[t, u]] = w2[key][[u, t]]
                if with_label:
                    w2["L"][[t, u]] = w2["L"][[u, t]]
                v = T.discrete_loss(spec, w2, X, y)
                if v < best[0] - 1e-9:
                    best = (v, w2)
    if best[1] is None:
        return w, cur, False
    return best[1], best[0], True


def polish_plus(spec, w, X, y, time_limit=None, max_rounds=100):
    """1-flip polish + swap moves + pattern permutations, to a local optimum of all three."""
    t0 = time.time()
    w, cur, _ = TR.polish(spec, w, X, y)
    stats = dict(swaps=0, perms=0, rounds=0)
    for r in range(max_rounds):
        stats["rounds"] = r + 1
        w, cur, imp_s = swap_pass(spec, w, X, y, cur)
        w, cur, imp_p = permute_pass(spec, w, X, y, cur)
        stats["swaps"] += int(imp_s)
        stats["perms"] += int(imp_p)
        if not (imp_s or imp_p):
            break
        w, cur, _ = TR.polish(spec, w, X, y)
        if time_limit and time.time() - t0 > time_limit:
            break
    return w, cur, stats


def perturb(spec, w, X, y, rng, strength=3):
    """Kick one random pattern: with prob 1/2 replace it by a random positive example's items
    restricted to a few of them, else flip `strength` random item bits."""
    w = {k_: v.copy() for k_, v in w.items()}
    t = int(rng.integers(spec.k))
    if rng.random() < 0.5:
        pool = np.flatnonzero(y == 1) if (y is not None and (y == 1).any()) else np.arange(len(X))
        row = X[rng.choice(pool)].astype(bool)
        present = np.flatnonzero(row)
        keep = rng.choice(present, size=min(len(present), int(rng.integers(1, 5))), replace=False) \
            if len(present) else []
        w["A"][t] = 0
        w["A"][t, keep] = 1
        if spec.soft:
            w["alpha"][t] = max(1, len(keep))
    else:
        idx = rng.choice(spec.m, size=min(strength, spec.m), replace=False)
        w["A"][t, idx] ^= 1
    if spec.task in ("rl", "pdt") and rng.random() < 0.3:
        key = "L"
        i = int(rng.integers(len(w[key])))
        w[key][i] ^= 1
    return w


def ils(spec, w, X, y, budget_s=60.0, seed=0, max_iters=100000):
    """Iterated local search from model w. Returns (best w, best loss, trace[(secs, loss)], iters)."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    w, cur, _ = polish_plus(spec, w, X, y)
    best_w, best = {k_: v.copy() for k_, v in w.items()}, cur
    trace = [(time.time() - t0, best)]
    it = 0
    for it in range(1, max_iters + 1):
        if time.time() - t0 > budget_s:
            break
        w2 = perturb(spec, w, X, y, rng)
        w2, v, _ = polish_plus(spec, w2, X, y)
        if v <= cur:  # accept sideways moves (plateaus are common with integer losses)
            w, cur = w2, v
            if v < best - 1e-9:
                best_w, best = {k_: x.copy() for k_, x in w2.items()}, v
                trace.append((time.time() - t0, best))
    return best_w, best, trace, it
