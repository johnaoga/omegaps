#!/usr/bin/env python3
"""F9: BoolXAI (Rosenberg et al. 2023) as a baseline.

BoolXAI learns ONE Boolean formula over literals (items and their negations) with And, Or, AtLeast(k),
AtMost(k) and Choose(k) operators, by simulated annealing over local moves, under caps on complexity
(#operators + #literals) and depth. It has m-of-n gates (AtLeast) like our alpha-gates, but solves
classification only, with no rule lists or trees, no gradient stage and no certificates. Code: boolxai 1.0.0
(pip, installed without its numpy/scikit-learn pins). The search is BoolXAI's own; we only change:
  - metric: accuracy (= our objective, errors), computed with np.mean, not sklearn (faster, same value);
  - time budgets: each fit gets a wall-clock budget, split into `starts` annealing runs whose schedule
    length is set from the measured iteration rate (BoolXAI itself counts iterations);
  - max_samples=None (every start sees all training rows), num_jobs=1 (one core, as our runs).
Its predict() fails under scikit-learn >= 1.6 (estimator tags), so we evaluate best_rule_ directly.

Parts:
  cv  : the F7 protocol on the 37 datasets (13 CP4IM + 24 X6, outer omegaps 10-fold CV, fold-wise
        binarisation), one job = (dataset, fold): 370 jobs. Grid max_complexity in {5, 8, 12, 20, 30, 50}
        x regularization in {1e-4 (default), 1e-3, 1e-2}, max_depth 3 (default), all operators: 18
        settings, chosen by the same 5-fold inner CV (sum of inner test errors; ties: smaller complexity,
        then larger regularization), inner fits 3 s, refit best of 3 seeds x 10 s (the F7 budgets).
  opt : training error at equal time, the 13 CP4IM sets x 10 seeds, 150 s (X2 budget), two languages:
        native (all operators, depth 3, no complexity cap) and gates (Or, And, AtLeast; depth 2, no cap),
        which contains every CL alpha-gate circuit (and allows negated items and any number of gates).
        Pairs with F8's alpha part (cl, k = 5, gate restarts and gate hybrid, same seeds and budget).
        Plus the native language at 10x the budget (1,500 s, seeds 0-2): BoolXAI is Python and runs a few
        hundred to a few thousand moves per second, so this separates its search from its speed. 299 jobs.

  lim : BoolXAI under the F7 trees' shared literal limits L in {7, 15, 31}, same folds, one job = (dataset, fold):
        370 jobs. BoolXAI caps complexity (operators + literals), not literals, so we add a literal cap: a proposed
        move that would exceed it is drawn again (only add_literal adds a literal; BoolXAI treats its own
        complexity cap the same way), and the random start has at most that many literals. Candidates: cap
        l in {3, 5, 7, 10, 15, 20, 31} x regularization in {1e-4, 1e-3, 1e-2}, depth <= 3, all operators, each fit
        once on the 5 inner splits (3 s); for each L the candidate with l <= L and the fewest inner test errors
        is chosen (ties: smaller l, then larger regularization), as F7 chooses trees, and refit (best of 3 x 10 s).
        Every returned formula is checked to have at most L literals.

  python relax/f9_boolxai.py cv --index 0
  python relax/f9_boolxai.py opt --index 0
  python relax/f9_boolxai.py pilot            # starts per fit, on 4 datasets
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402

from f7_size import datasets, split_paths  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
COMPLEXITY = (5, 8, 12, 20, 30, 50)
REG = (1e-4, 1e-3, 1e-2)
LIT_CAPS = (3, 5, 7, 10, 15, 20, 31)
LIMITS = (7, 15, 31)
_MAX_LIT = [None]  # literal cap of the current fit (None: none)


def _install_literal_cap():
    """Literal cap inside BoolXAI: redraw proposals over the cap, and cap the random start."""
    from copy import deepcopy

    from boolxai.classifiers import rule_classifier as rc

    if getattr(rc, "_f9_capped", False):
        return
    orig_propose, orig_random = rc.RuleClassifier._propose_local_move, rc.generate_random_rule

    def propose(current_rule, *args):
        for _ in range(10000):
            r = orig_propose(current_rule, *args)
            if _MAX_LIT[0] is None or size(r)["literals"] <= _MAX_LIT[0]:
                return r
        return deepcopy(current_rule)

    def random_rule(literal_indices, max_num_literals, *args):
        if _MAX_LIT[0] is not None:
            max_num_literals = max(2, min(max_num_literals, _MAX_LIT[0]))
        return orig_random(literal_indices, max_num_literals, *args)

    rc.RuleClassifier._propose_local_move = staticmethod(propose)
    rc.generate_random_rule = random_rule
    rc._f9_capped = True
STARTS = 4  # annealing runs per fit: `pilot` showed no clear winner among 1, 4, 16; 4 gives ~500-iteration
            # schedules at the 3 s inner budget, BoolXAI's default schedule length


def accuracy(y_true, y_pred, sample_weight=None):
    """sklearn.metrics.accuracy_score without its input checks."""
    assert sample_weight is None
    return float(np.mean(y_true == y_pred))


def languages():
    from boolxai import Operator
    from boolxai.rules import all_operator_classes
    return {"native": dict(operators=all_operator_classes, max_depth=3),
            "gates": dict(operators=[Operator.Or, Operator.And, Operator.AtLeast], max_depth=2)}


def size(rule):
    from boolxai.rules import Literal
    nodes = rule.flatten() if hasattr(rule, "flatten") else [rule]
    return dict(literals=int(sum(isinstance(n, Literal) for n in nodes)), complexity=int(rule.complexity()),
                depth=int(rule.depth()) if hasattr(rule, "depth") else 0)


def fit(X, y, budget, seed, max_complexity, regularization=1e-4, lang="native", starts=STARTS, max_literals=None):
    """BoolXAI within `budget` seconds: one short run to measure the iteration rate, then `starts` annealing
    runs whose schedules fill the rest. Returns the best rule by BoolXAI's own (regularised) objective."""
    from boolxai import BoolXAI

    _install_literal_cap()
    _MAX_LIT[0] = max_literals
    t0 = time.perf_counter()
    deadline = t0 + budget
    stop = lambda loc, glob: time.perf_counter() > deadline  # noqa: E731
    kw = dict(max_complexity=max_complexity, regularization=regularization, metric=accuracy, max_samples=None,
              num_jobs=1, on_iteration=stop, **languages()[lang])
    X = np.ascontiguousarray(X, dtype=np.uint8)
    y = np.asarray(y).astype(np.uint8)
    warm = 50
    c = BoolXAI.RuleClassifier(num_iterations=warm, num_starts=1, random_state=seed, **kw).fit(X, y)
    cands = [(c.best_rule_, c.best_score_)]
    rate = warm / max(time.perf_counter() - t0, 1e-6)
    left = deadline - time.perf_counter()
    iters = 0
    if left > 0:
        n_it = max(100, int(rate * left / starts))
        c = BoolXAI.RuleClassifier(num_iterations=n_it, num_starts=starts, random_state=seed + 7919, **kw).fit(X, y)
        cands += list(zip(c.rules_, c.scores_))
        iters = n_it
    rule, _ = max(cands, key=lambda rs: rs[1] - regularization * rs[0].complexity())
    if max_literals is not None:
        assert size(rule)["literals"] <= max_literals, (str(rule), max_literals)
    pred = np.asarray(rule.evaluate(X, check=False), bool)
    return dict(rule=rule, train_err=int((pred != y.astype(bool)).sum()), iters_per_start=iters,
                elapsed_s=time.perf_counter() - t0, **size(rule))


def errors(rule, X, y):
    return int((np.asarray(rule.evaluate(np.ascontiguousarray(X, dtype=np.uint8), check=False), bool)
                != np.asarray(y).astype(bool)).sum())


# ------------------------------------------------------------------------------------ parts
def cv_jobs():
    return [dict(dataset=d, path=p, fold=i) for d, p in datasets() for i in range(10)]


def opt_jobs():
    return [dict(dataset=d, path=os.path.join("data/cp4im", d + ".dat"), seed=s, lang=g)
            for d in CP4IM for s in range(10) for g in ("native", "gates")] + \
           [dict(dataset=d, path=os.path.join("data/cp4im", d + ".dat"), seed=s, lang="native", budget=1500.0)
            for d in CP4IM for s in range(3)]


def run_cv(j, a):
    X, y = D.load_source(j["path"])
    folds = D.stratified_folds(y, 10, D.CV_SEED)
    (Xtr, ytr, Xte, yte), splits = split_paths(None, X, y, folds, j["fold"], 1000 + j["fold"])
    grid = []
    for cx, reg in itertools.product(COMPLEXITY, REG):
        e = [errors(fit(a_, b_, a.inner_budget, 0, cx, reg)["rule"], c_, d_) for a_, b_, c_, d_ in splits]
        grid.append(dict(complexity=cx, reg=reg, inner_err=int(np.sum(e))))
    sel = min(grid, key=lambda g: (g["inner_err"], g["complexity"], -g["reg"]))
    best = None
    for s in range(3):
        r = fit(Xtr, ytr, a.budget, s, sel["complexity"], sel["reg"])
        obj = (len(ytr) - r["train_err"]) / len(ytr) - sel["reg"] * r["complexity"]
        if best is None or obj > best[0] + 1e-12:
            best = (obj, r)
    r = best[1]
    te = errors(r["rule"], Xte, yte)
    return dict({k: v for k, v in j.items() if k != "path"}, n_train=int(len(ytr)), n_test=int(len(yte)), grid=grid,
                sel_complexity=sel["complexity"], sel_reg=sel["reg"], train_err=r["train_err"], test_err=te,
                train_acc=1 - r["train_err"] / len(ytr), test_acc=1 - te / len(yte), literals=r["literals"],
                complexity=r["complexity"], depth=r["depth"], iters_per_start=r["iters_per_start"], rule=str(r["rule"]))


def run_lim(j, a):
    X, y = D.load_source(j["path"])
    folds = D.stratified_folds(y, 10, D.CV_SEED)
    (Xtr, ytr, Xte, yte), splits = split_paths(None, X, y, folds, j["fold"], 1000 + j["fold"])
    grid = []
    for cap, reg in itertools.product(LIT_CAPS, REG):
        e = [errors(fit(a_, b_, a.inner_budget, 0, None, reg, max_literals=cap)["rule"], c_, d_)
             for a_, b_, c_, d_ in splits]
        grid.append(dict(cap=cap, reg=reg, inner_err=int(np.sum(e))))
    res = dict({k: v for k, v in j.items() if k != "path"}, n_train=int(len(ytr)), n_test=int(len(yte)), grid=grid,
               limits={})
    for L in LIMITS:
        sel = min((g for g in grid if g["cap"] <= L), key=lambda g: (g["inner_err"], g["cap"], -g["reg"]))
        best = None
        for s in range(3):
            r = fit(Xtr, ytr, a.budget, s, None, sel["reg"], max_literals=sel["cap"])
            obj = (len(ytr) - r["train_err"]) / len(ytr) - sel["reg"] * r["complexity"]
            if best is None or obj > best[0] + 1e-12:
                best = (obj, r)
        r = best[1]
        assert r["literals"] <= L
        te = errors(r["rule"], Xte, yte)
        res["limits"][str(L)] = dict(cap=sel["cap"], reg=sel["reg"], inner_err=sel["inner_err"],
                                     train_acc=1 - r["train_err"] / len(ytr), test_acc=1 - te / len(yte),
                                     n_literals=r["literals"], complexity=r["complexity"], depth=r["depth"],
                                     rule=str(r["rule"]))
    return res


def run_opt(j, a):
    X, y = D.load_source(j["path"])
    r = fit(X, y, j.get("budget", a.opt_budget), j["seed"], None, 0.0, lang=j["lang"])
    assert errors(r["rule"], X, y) == r["train_err"]
    return dict({k: v for k, v in j.items() if k != "path"}, n=int(len(y)), train_err=r["train_err"],
                literals=r["literals"], complexity=r["complexity"], depth=r["depth"],
                iters_per_start=r["iters_per_start"], elapsed_s=r["elapsed_s"], rule=str(r["rule"]))


def pilot(a):
    """Training error after 10 s for 1, 4 and 16 starts, regularization 0, no complexity cap."""
    for ds in ("aust", "krkp", "spli", "ttt"):
        X, y = D.load_source(os.path.join("data/cp4im", ds + ".dat"))
        for lang, st in itertools.product(("native", "gates"), (1, 4, 16)):
            e = [fit(X, y, a.budget, s, None, 0.0, lang=lang, starts=st) for s in range(3)]
            print(ds, lang, st, [r["train_err"] for r in e], [r["literals"] for r in e],
                  [r["iters_per_start"] for r in e], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["cv", "lim", "opt", "pilot"])
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--inner-budget", type=float, default=3.0)
    ap.add_argument("--budget", type=float, default=10.0)
    ap.add_argument("--opt-budget", type=float, default=150.0)
    ap.add_argument("--out", default="results/f9")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.part == "pilot":
        return pilot(a)
    J = opt_jobs() if a.part == "opt" else cv_jobs()
    if a.list:
        print(len(J))
        return
    od = os.path.join(a.out, a.part)
    os.makedirs(od, exist_ok=True)
    for i in (a.index if a.index is not None else range(len(J))):
        out = os.path.join(od, f"{i}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        res = dict(cv=run_cv, lim=run_lim, opt=run_opt)[a.part](J[i], a)
        res.update(job=i, wall_s=time.time() - t0)
        with open(out + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(out + ".tmp", out)
        print(i, json.dumps({k: v for k, v in res.items() if k not in ("grid", "rule", "limits")}),
              {L: (v["cap"], round(v["test_acc"], 4), v["n_literals"]) for L, v in res.get("limits", {}).items()},
              flush=True)


if __name__ == "__main__":
    main()
