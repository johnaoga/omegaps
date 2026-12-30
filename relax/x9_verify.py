#!/usr/bin/env python3
"""Brute-force check of the X9 column-generation bounds on random tiny instances.

For each instance (m <= 6 items, <= 40 rows, K in {2, 3}): enumerate every conjunction (columns
deduplicated by their full training cover: the cover quotient, the same master as x9_colgen. Two
conjunctions with one cover are interchangeable in the integer problem, so the quotient LP is a valid
relaxation; for disagg it can be STRONGER than an LP with one column per conjunction, because weight
split over duplicate columns would weaken zeta_i >= w_k), solve the *full* agg and disagg LPs with all columns, and compute the
exact integer optimum (best DNF with at most K terms) by enumeration. A column-generation run is
correct when its certified bound is at most the integer optimum and, when it reports convergence,
its LP value equals the full LP.

  python relax/x9_verify.py --n 200 [--module path/to/x9_colgen.py]
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(path):
    spec = importlib.util.spec_from_file_location("x9mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXAMPLE = ([[0, 0, 0]] * 3 + [[1, 1, 0]] * 3 + [[1, 0, 0]] + [[0, 1, 0]] * 3 + [[1, 0, 1]] * 2,
           [1] * 6 + [0] * 6, 3)   # reported counterexample: optimum 3 (A and B); old disagg driver certified 4


def instance(rng, mmax=6):
    m = int(rng.integers(2, mmax + 1))
    n = int(rng.integers(6, 41))
    X = (rng.random((n, m)) < rng.uniform(0.3, 0.7)).astype(np.uint8)
    y = rng.random(n) < rng.uniform(0.3, 0.7)
    return X, y, int(rng.integers(2, 4))


def brute(C, X, y, K):
    Xu, yu, cnt = C.merge_rows(X, y)
    XP, XZ, cP, cZ = Xu[yu], Xu[~yu], cnt[yu], cnt[~yu]
    m = X.shape[1]
    cols, keys = [], set()
    for r in range(m + 1):
        for c in itertools.combinations(range(m), r):
            cp = XP[:, list(c)].all(1) if c else np.ones(len(XP), bool)
            cz = XZ[:, list(c)].all(1) if c else np.ones(len(XZ), bool)
            key = (cp.tobytes(), cz.tobytes())
            if key not in keys:
                keys.add(key)
                cols.append((cp, cz))
    covP = np.stack([c[0] for c in cols])
    covZ = np.stack([c[1] for c in cols])
    lp = {d: C.solve_rmp(covP, covZ, cP, cZ, K, disagg=d)[0] for d in (False, True)}
    best = int(cP.sum())  # empty DNF: every positive wrong
    for r in range(1, K + 1):
        for S in itertools.combinations(range(len(cols)), r):
            p = covP[list(S)].any(0)
            z = covZ[list(S)].any(0)
            best = min(best, int(cP[~p].sum() + cZ[z].sum()))
    return lp, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mmax", type=int, default=6, help="largest number of items")
    ap.add_argument("--price-limit", type=float, default=30.0,
                    help="seconds per pricing round; tiny values force time-outs (Lagrangian bounds)")
    ap.add_argument("--module", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "x9_colgen.py"))
    a = ap.parse_args()
    C = load(a.module)
    import contextlib
    import io
    rng = np.random.default_rng(a.seed)
    stats = {d: dict(above_opt=0, above_lp=0, lp_mismatch=0, converged=0) for d in (False, True)}
    worst = {False: 0.0, True: 0.0}
    for t in range(a.n + 1):
        if t == 0:
            X, y, K = np.array(EXAMPLE[0], np.uint8), np.array(EXAMPLE[1], bool), EXAMPLE[2]
        else:
            X, y, K = instance(rng, a.mmax)
        lp, opt = brute(C, X, y, K)
        for d in (False, True):
            with contextlib.redirect_stdout(io.StringIO()):
                r = C.run(X, y, K, 60, a.price_limit, disagg=d)
            st = stats[d]
            st["above_opt"] += r["lb_int"] > opt
            st["above_lp"] += r["lb"] > lp[d] + 1e-6
            worst[d] = max(worst[d], r["lb"] - lp[d])
            st["converged"] += bool(r["converged"])
            if r["converged"] and abs(r["lp"] - lp[d]) > 1e-6:
                st["lp_mismatch"] += 1
            if t == 0:
                print(f"example ({'disagg' if d else 'agg'}): optimum {opt}, full LP {lp[d]:.3f}, certified {r['lb_int']}")
            assert lp[d] <= opt + 1e-6, ("full LP above the integer optimum", d, lp[d], opt)
    for d in (False, True):
        st = stats[d]
        print(f"{'disagg' if d else 'agg'}: {a.n + 1} instances (m <= {a.mmax}, price limit {a.price_limit} s), "
              f"{st['converged']} converged; bound above integer optimum: {st['above_opt']}; "
              f"bound above the full LP: {st['above_lp']} (worst excess {worst[d]:.3f}); "
              f"converged LP != full LP: {st['lp_mismatch']}")
    bad = sum(stats[d][k] for d in (False, True) for k in ("above_opt", "above_lp", "lp_mismatch"))
    if bad:  # fail closed (audit A1): a CI run must not accept an invalid bound
        print(f"FAIL: {bad} violations", file=sys.stderr)
        sys.exit(1)
    print("OK: no violations")


if __name__ == "__main__":
    main()
