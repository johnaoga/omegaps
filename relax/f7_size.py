#!/usr/bin/env python3
"""F7: are m-of-n gates better than itemsets at equal size, with tuned k and lambda, on the 37 X6 datasets?

Datasets: the 13 CP4IM sets (data/cp4im) and the 24 X6 sets (data/x6). Outer split: the omegaps
10-fold CV (stratified, seed 42), as X4 and X6.

Mode `circ` -- circuits, one job = (dataset, family, fold): 37 x 4 x 10 = 1480 jobs.
  Families cl, rl (itemsets) and cl_a, rl_a (alpha-gates), with ONE grid for all of them:
  k in {1, 2, 3, 5, 8, 10}, lambda in {0, 0.5, 1, 2} (cost per selected item, in training errors).
  (k, lambda) chosen by stratified 5-fold inner CV (sum of inner test errors; ties go to the smaller k,
  then the larger lambda), refit on the outer training part. Fits: Rust local search, all moves, random
  start, gate restarts (F1) for alpha-gates; inner fits 1 seed x 3 s, refits best of 3 seeds x 10 s
  (the X4 protocol). Also the fixed k = 5, lambda = 0 setting of X6 for reference.

Mode `trees` -- trees under one shared limit on literals, one job = (dataset, fold): 370 jobs.
  Test families (each also has every single item):
    items  : the items
    sets   : + mined itemsets (MMRFS, Cheng et al. 2007, as E6d; budget 50)
    mofn   : + m-of-n tests = the alpha-gates of local-search gate circuits (cl_a and rl_a, k = 5,
             seeds 0-1, 3 s each, gate restarts) as Boolean columns (AND gates count as itemsets)
  A candidate is (depth d, test-size cap s): a DL8.5 tree of depth <= d over the family's tests with
  at most s literals each, so it has at most (2^d - 1) s literals. For each limit L in {7, 15, 31}, a
  family may use every candidate with (2^d - 1) s <= L (s = 1 for items; sets s in {1, 2, 3}; mofn s
  in {1, 2, 3, 4, 5, 7, 10, 15, 31}; d <= 5). The candidate is chosen by 5-fold inner CV (ties: smaller
  bound, then fewer literals); tests are rebuilt on every inner training part, so nothing leaks.
  The limit is structural, so every tree respects it whatever it learns.

  python relax/f7_size.py circ --list
  python relax/f7_size.py circ --index 0 --out results/f7
  python relax/f7_size.py trees --index 0 --out results/f7
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402
from omegaps_relax import search as SR  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
LAMS = (0.0, 0.5, 1.0, 2.0)
SIZES = (1, 2, 3, 5, 8, 10)
FAMILIES = {"cl": ("cl", False), "rl": ("rl", False), "cl_a": ("cl", True), "rl_a": ("rl", True)}
LIMITS = (7, 15, 31)
CAPS = {"items": (1,), "sets": (1, 2, 3), "mofn": (1, 2, 3, 4, 5, 7, 10, 15, 31)}
MAX_DEPTH = 5


def datasets(root="."):
    x6 = sorted(f[:-4] for f in os.listdir(os.path.join(root, "data/x6")) if f.endswith(".dat"))
    return [(d, os.path.join(root, "data/cp4im", d + ".dat")) for d in CP4IM] + \
           [(d, os.path.join(root, "data/x6", d + ".dat")) for d in x6]


def circ_jobs():
    return [dict(dataset=d, path=p, family=f, fold=i) for d, p in datasets() for f in FAMILIES for i in range(10)]


def tree_jobs():
    return [dict(dataset=d, path=p, fold=i) for d, p in datasets() for i in range(10)]


def split_paths(tmp, X, y, folds, fold, inner_seed):
    """Outer train/test arrays and the 5 inner splits (arrays)."""
    Xtr, ytr, Xte, yte = D.train_test(X, y, folds, fold)
    inner = D.stratified_folds(ytr, 5, inner_seed)
    src = D.train_part(X, folds, fold)  # raw rows if X is a RawData: inner parts are encoded on their own
    splits = [D.train_test(src, ytr, inner, f) for f in range(5)]
    return (Xtr, ytr, Xte, yte), splits


def ls_fit(path, task, soft, k, lam, budget, seeds, test=()):
    best = None
    for s in range(seeds):
        r = LS.run_ls(path, task, k=k, soft=soft, moves="full", start="random", budget=budget, seed=s, lam=lam,
                      test_data=test, gate_kick=soft)
        if best is None or r["best_obj"] < best["best_obj"] - 1e-9:
            best = r
    return best


# ------------------------------------------------------------------------------------ circuits
def run_circ(j, a):
    task, soft = FAMILIES[j["family"]]
    X, y = D.load_source(j["path"])  # fold-wise binarisation when a raw table exists (audit A3)
    folds = D.stratified_folds(y, 10, D.CV_SEED)
    (Xtr, ytr, Xte, yte), splits = split_paths(None, X, y, folds, j["fold"], 1000 + j["fold"])
    tmp = tempfile.mkdtemp(prefix="f7c_")
    try:
        ptr, pte = os.path.join(tmp, "tr.ombp"), os.path.join(tmp, "te.ombp")
        LS.write_ombp(ptr, Xtr, ytr)
        LS.write_ombp(pte, Xte, yte)
        ip = []
        for f, (a_, b_, c_, d_) in enumerate(splits):
            p1, p2 = os.path.join(tmp, f"i{f}tr.ombp"), os.path.join(tmp, f"i{f}te.ombp")
            LS.write_ombp(p1, a_, b_)
            LS.write_ombp(p2, c_, d_)
            ip.append((p1, p2))
        grid = []
        for k, lam in itertools.product(SIZES, LAMS):
            errs = [ls_fit(p1, task, soft, k, lam, a.inner_budget, 1, test=[p2])["test"][0]["errors"] for p1, p2 in ip]
            grid.append(dict(k=k, lam=lam, inner_err=int(np.sum(errs))))
        sel = min(grid, key=lambda g: (g["inner_err"], g["k"], -g["lam"]))
        res = dict({k_: v for k_, v in j.items() if k_ != "path"}, n_train=int(len(ytr)), n_test=int(len(yte)),
                   grid=grid, sel_k=sel["k"], sel_lam=sel["lam"])
        for mode, (k, lam) in (("fixed", (5, 0.0)), ("cv", (sel["k"], sel["lam"]))):
            r = ls_fit(ptr, task, soft, k, lam, a.budget, 3, test=[pte])
            spec = T.Spec(task, Xtr.shape[1], k=k, soft=soft)
            assert T.discrete_loss(spec, r["w"], Xtr, ytr) == r["best_err"]
            sz = SR.model_size(spec, r["w"], Xtr)
            res[mode] = dict(k=k, lam=lam, train_err=r["best_err"], test_err=r["test"][0]["errors"],
                             train_acc=1 - r["best_err"] / len(ytr), test_acc=1 - r["test"][0]["errors"] / len(yte),
                             n_patterns=sz["n_patterns"], n_literals=sz["n_literals"], alpha=sz["alpha"],
                             n_literals_all=sz["n_literals_all"],  # audit A7: every pattern, as deployed
                             n_literals_deployed=int(sum(len(v) for v, on in zip(r["model"]["items"],
                                                                                 r["model"].get("S", [1] * k)) if on)),
                             model=r["model"]["items"], top=r["model"].get("S", r["model"].get("L")))
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------------------------ trees
def gate_patterns(Xtr, ytr, budget=3.0, seeds=2):
    tmp = tempfile.mkdtemp(prefix="f7g_")
    try:
        p = os.path.join(tmp, "tr.ombp")
        LS.write_ombp(p, Xtr, ytr)
        circ = []
        for task in ("cl", "rl"):
            for s in range(seeds):
                r = LS.run_ls(p, task, k=5, soft=True, moves="full", start="random", budget=budget, seed=s,
                              gate_kick=True)
                w = r["w"]
                pats = [dict(items=np.flatnonzero(w["A"][t]).tolist(), alpha=int(w["alpha"][t])) for t in range(len(w["A"]))]
                circ.append(dict(soft=True, patterns=pats))
        return circ
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def family_cols(fam, Xtr, ytr, Xte):
    import e6d_positioning as E
    cols = E.Cols(Xtr, Xte)
    info = {}
    if fam == "sets":
        sets, info = E.mmrfs_sets(Xtr, ytr, 50)
        cols.add_sets(Xtr, Xte, sets)
        info = dict(n_sets=len(sets), **info)
    elif fam == "mofn":
        info = dict(n_mofn=E.mofn_columns(cols, Xtr, Xte, gate_patterns(Xtr, ytr)))
    return cols, info


def subset(cols, s):
    import e6d_positioning as E
    out = E.Cols.__new__(E.Cols)
    keep = [i for i, z in enumerate(cols.size) if z <= s]
    for at in ("tr", "te", "size", "items", "kind"):
        setattr(out, at, [getattr(cols, at)[i] for i in keep])
    return out


def candidates(fam):
    out = []
    for s in CAPS[fam]:
        for d in range(1, MAX_DEPTH + 1):
            if (2 ** d - 1) * s <= max(LIMITS):
                out.append((d, s))
    return out


def fit_all(fam, Xtr, ytr, Xte, yte, a, cache):
    """{(d, s): row} for one split; (d, 1) fits are shared across families through `cache`."""
    import e6d_positioning as E
    cols, info = family_cols(fam, Xtr, ytr, Xte)
    rows = {}
    for d, s in candidates(fam):
        if s == 1 and (d, 1) in cache:
            rows[(d, s)] = cache[(d, 1)]
            continue
        sub = subset(cols, s)
        if s > 1 and len(sub.size) == Xtr.shape[1]:   # no composite test this small: the items tree
            rows[(d, s)] = rows[(d, 1)]
            continue
        row, _ = E.fit_dl85(sub, ytr, yte, d, a.tl_small if d <= 3 else a.tl_large)
        row = {k_: v for k_, v in row.items()}
        row["test_err"] = None if not row["found"] else int(round((1 - row["test_acc"]) * len(yte)))
        rows[(d, s)] = row
        if s == 1:
            cache[(d, 1)] = row
    return rows, info


def run_trees(j, a):
    X, y = D.load_source(j["path"])  # fold-wise binarisation when a raw table exists (audit A3)
    folds = D.stratified_folds(y, 10, D.CV_SEED)
    (Xtr, ytr, Xte, yte), splits = split_paths(None, X, y, folds, j["fold"], 1000 + j["fold"])
    res = dict({k_: v for k_, v in j.items() if k_ != "path"}, n_train=int(len(ytr)), n_test=int(len(yte)), limits={})
    inner = {f: [] for f in CAPS}
    outer, infos = {}, {}
    for f_i, (a_, b_, c_, d_) in enumerate(splits):
        cache = {}
        for fam in CAPS:
            rows, _ = fit_all(fam, a_, b_, c_, d_, a, cache)
            inner[fam].append(rows)
    cache = {}
    for fam in CAPS:
        outer[fam], infos[fam] = fit_all(fam, Xtr, ytr, Xte, yte, a, cache)
    for L in LIMITS:
        res["limits"][str(L)] = {}
        for fam in CAPS:
            ok = [(d, s) for (d, s) in candidates(fam) if (2 ** d - 1) * s <= L]
            def score(c):
                tot = 0
                for rows in inner[fam]:
                    r = rows[c]
                    tot += r["test_err"] if r and r.get("found") else 10 ** 9
                return tot
            sel = min(ok, key=lambda c: (score(c), (2 ** c[0] - 1) * c[1],
                                         np.mean([rows[c].get("n_literals", 0) or 0 for rows in inner[fam]])))
            r = outer[fam][sel]
            res["limits"][str(L)][fam] = dict(depth=sel[0], cap=sel[1], bound=(2 ** sel[0] - 1) * sel[1],
                                              inner_err=score(sel), found=r["found"], train_acc=r.get("train_acc"),
                                              test_acc=r.get("test_acc"), n_literals=r.get("n_literals"),
                                              n_internal=r.get("n_internal"), mofn_tests=r.get("mofn_tests"),
                                              itemset_tests=r.get("itemset_tests"), timeout=r.get("timeout"))
    res["outer_info"] = infos
    res["outer_all"] = {fam: {f"{d},{s}": {k_: rows.get(k_) for k_ in ("test_acc", "train_acc", "n_literals", "timeout")}
                              for (d, s), rows in outer[fam].items() if rows} for fam in CAPS}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["circ", "trees"])
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--inner-budget", type=float, default=3.0)
    ap.add_argument("--budget", type=float, default=10.0)
    ap.add_argument("--tl-small", type=float, default=20.0, help="DL8.5 time limit, depth <= 3")
    ap.add_argument("--tl-large", type=float, default=60.0, help="DL8.5 time limit, depth 4-5")
    ap.add_argument("--out", default="results/f7")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    J = circ_jobs() if a.mode == "circ" else tree_jobs()
    if a.list:
        print(len(J))
        return
    od = os.path.join(a.out, a.mode)
    os.makedirs(od, exist_ok=True)
    for i in (a.index if a.index is not None else range(len(J))):
        out = os.path.join(od, f"{i}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        res = (run_circ if a.mode == "circ" else run_trees)(J[i], a)
        res.update(job=i, wall_s=time.time() - t0)
        with open(out + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(out + ".tmp", out)
        if a.mode == "circ":
            print(i, J[i]["dataset"], J[i]["family"], J[i]["fold"],
                  {m: (res[m]["k"], res[m]["lam"], round(res[m]["test_acc"], 4), res[m]["n_literals"]) for m in ("fixed", "cv")},
                  f"{res['wall_s']:.0f}s", flush=True)
        else:
            print(i, J[i]["dataset"], J[i]["fold"], {L: {f: (v["depth"], v["cap"], v["test_acc"] and round(v["test_acc"], 4),
                                                              v["n_literals"]) for f, v in d.items()}
                                                      for L, d in res["limits"].items()}, f"{res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
