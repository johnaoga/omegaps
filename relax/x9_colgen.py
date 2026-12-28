#!/usr/bin/env python3
"""X9: an LP lower bound over whole patterns by column generation (after Dash et al., 2018),
adapted to 0-1 loss, for concept learning (a DNF of at most K terms).

Columns are conjunctions k (all of them, implicitly), w_k in [0, 1]; rows are merged duplicates
with multiplicity c_i. The LP

  min  sum_{i in P} c_i xi_i + sum_{i in Z} c_i zeta_i
  s.t. xi_i + sum_{k covers i} w_k >= 1                      (i positive)
       zeta_i >= (1/K) sum_{k covers i} w_k                  (i negative)
       sum_k w_k <= K,   w in [0, 1],  xi, zeta >= 0

is a relaxation of the K-term DNF problem with 0-1 loss: a selected set of at most K terms covers
a negative row at most K times and at least once if it errs, so zeta_i = [covered] satisfies the
row. (Dash et al. charge each covering term on a negative -- the Hamming loss -- which overcounts
the 0-1 error, so their LP is not a lower bound on it.)

Lower bound at every iteration (Lagrangian / Farley): for any multipliers mu_i in [0, c_i] on the
positive rows and nu_i in [0, c_i] on the negative rows,
  LB = sum_i mu_i + K * min(0, min_k d_k),   d_k = (1/K) sum_{Z, k covers} nu_i - sum_{P, k covers} mu_i,
valid for the LP and for the integer problem. Pricing max_k -d_k is solved exactly by depth-first
branch and bound over conjunctions (bound: the mu-weight of the covered positives; items that do
not shrink the cover are skipped); on a time-out the largest bound of the open nodes is used,
so the bound stays valid. Duals come from HiGHS (scipy). Errors are integers: ceil(LB).

  python relax/x9_colgen.py --index 0 --out results/x9      # 13 CP4IM sets x K in {3, 5, 10}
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
from scipy.optimize import linprog  # noqa: E402
from scipy.sparse import csr_matrix, hstack, identity, vstack  # noqa: E402

from omegaps_relax import data as D  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
KS = (3, 5, 10)


def merge_rows(X, y):
    key = np.concatenate([X.astype(np.uint8), y[:, None].astype(np.uint8)], 1)
    u, cnt = np.unique(key, axis=0, return_counts=True)
    return u[:, :-1].astype(bool), u[:, -1].astype(bool), cnt.astype(float)


def solve_rmp(covP, covZ, cP, cZ, K, disagg=False):
    """covP: C x |P| bool, covZ: C x |Z| bool. Returns (value, w, mu, nu, gamma); nu = duals of the
    aggregated negative rows. disagg: also zeta_i >= w_k for every generated k covering i."""
    C, nP, nZ = covP.shape[0], covP.shape[1], covZ.shape[1]
    # variables: w (C), xi (nP), zeta (nZ)
    c = np.concatenate([np.zeros(C), cP, cZ])
    A1 = hstack([-csr_matrix(covP.T.astype(float)), -identity(nP), csr_matrix((nP, nZ))])
    A2 = hstack([csr_matrix(covZ.T.astype(float)) / K, csr_matrix((nZ, nP)), -identity(nZ)])
    A3 = hstack([csr_matrix(np.ones((1, C))), csr_matrix((1, nP + nZ))])
    blocks, rhs = [A1, A2, A3], [-np.ones(nP), np.zeros(nZ), [K]]
    if disagg:
        kk, ii = np.nonzero(covZ)
        if len(kk):
            nr = len(kk)
            Wm = csr_matrix((np.ones(nr), (np.arange(nr), kk)), shape=(nr, C))
            Zm = csr_matrix((-np.ones(nr), (np.arange(nr), ii)), shape=(nr, nZ))
            blocks.append(hstack([Wm, csr_matrix((nr, nP)), Zm]))
            rhs.append(np.zeros(nr))
    A = vstack(blocks).tocsr()
    b = np.concatenate(rhs)
    bounds = [(0, 1)] * C + [(0, None)] * (nP + nZ)
    r = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    assert r.status == 0, r.message
    lam = -r.ineqlin.marginals
    mu = np.clip(lam[:nP], 0, cP)
    nu = np.clip(lam[nP:nP + nZ], 0, cZ)
    return float(r.fun), r.x[:C], mu, nu, float(lam[nP + nZ])


def col_key(cp, cz):
    """Identity of a column: its full cover of the merged positive and negative rows."""
    return np.packbits(cp).tobytes() + b"|" + np.packbits(cz).tobytes()


def price(XP, XZ, mu, nu, K, time_limit, seen, top=20, min_gain=0.0):
    """Branch and bound for max over conjunctions of g = mu . cover_P - nu . cover_Z / K.
    Returns (up to `top` unseen columns with g > min_gain, best first; a valid upper bound on
    max g over all columns; proved; nodes). Without a time-out, every unseen column with
    g > min_gain is in the list when it has fewer than `top` entries.

    `seen` holds the col_key of every column already in the RMP. Columns are identified by their
    *full* cover (all merged rows, whatever their duals): two conjunctions with the same cover of
    the rows with non-zero duals can still differ on the other rows, and in the disaggregated
    master (and for RMP columns at their upper bound) such a column can matter. The closure
    shortcut therefore skips j only when it leaves the full cover unchanged (the same column, and
    the same subtree up to duplicates). An earlier version compared covers of the dual-filtered
    rows only and could certify a bound above the integer optimum."""
    import heapq
    t0 = time.time()
    mu = np.asarray(mu, float)
    nu = np.asarray(nu, float) / K
    m = XP.shape[1]
    found = []                      # min-heap (g, items, cp, cz) of unseen columns
    cp0, cz0 = np.ones(len(mu), bool), np.ones(len(nu), bool)
    best_all = float(mu.sum() - nu.sum())  # the empty conjunction
    pruned = -np.inf                # largest bound of a pruned node
    if col_key(cp0, cz0) not in seen and best_all > min_gain:
        found.append((best_all, (), cp0, cz0))
    keys = {col_key(cp0, cz0)}

    def thresh():
        return max(min_gain, found[0][0]) if len(found) >= top else min_gain

    stack = [((), cp0, cz0, 0)]
    nodes = 0
    while stack:
        if time.time() - t0 > time_limit:
            ub = max([best_all, pruned] + [float(mu[cp].sum()) for _, cp, _, _ in stack])
            return [(g, it) for g, it, _, _ in sorted(found, key=lambda t: -t[0])], ub, False, nodes
        items, cp, cz, start = stack.pop()
        nodes += 1
        for j in range(start, m):
            ncp = cp & XP[:, j]
            ncz = cz & XZ[:, j]
            if (ncp == cp).all() and (ncz == cz).all():
                continue  # j is in the closure of `items`: the same column
            ub = float(mu[ncp].sum())
            th = thresh()
            # prune only against the threshold for unseen columns (not against best_all)
            if ub <= th + 1e-12:
                pruned = max(pruned, ub)
                continue
            g = ub - float(nu[ncz].sum())
            it = items + (j,)
            best_all = max(best_all, g)
            if g > th + 1e-12:
                key = col_key(ncp, ncz)
                if key not in seen and key not in keys:
                    keys.add(key)
                    heapq.heappush(found, (g, it, ncp, ncz))
                    if len(found) > top:
                        heapq.heappop(found)
            stack.append((it, ncp, ncz, j + 1))
    return [(g, it) for g, it, _, _ in sorted(found, key=lambda t: -t[0])], max(best_all, pruned), True, nodes


def run(X, y, K, time_limit, price_limit, init_cols=(), disagg=False):
    Xu, yu, cnt = merge_rows(X, y)
    XP, XZ = Xu[yu], Xu[~yu]
    cP, cZ = cnt[yu], cnt[~yu]
    m = X.shape[1]
    def cover(Xs, c):
        return Xs[:, list(c)].all(1) if c else np.ones(len(Xs), bool)

    seen, cols = set(), []          # seen: col_key (full cover) of every RMP column
    for c in [()] + [(j,) for j in range(m)] + [tuple(c) for c in init_cols]:
        key = col_key(cover(XP, c), cover(XZ, c))
        if key not in seen:
            seen.add(key)
            cols.append(c)
    covP = np.stack([cover(XP, c) for c in cols])
    covZ = np.stack([cover(XZ, c) for c in cols])
    t0 = time.time()
    best_lb, hist = 0.0, []
    it = 0
    while True:
        it += 1
        z, w, mu, nu, gamma = solve_rmp(covP, covZ, cP, cZ, K, disagg)
        found, ub, proved, nodes = price(XP, XZ, mu, nu, K, price_limit, seen, min_gain=gamma + 1e-7)
        lb = float(mu.sum()) - K * max(0.0, ub)
        best_lb = max(best_lb, lb)
        hist.append(dict(it=it, rmp=z, lb=lb, max_gain=ub, gamma=gamma, proved=proved, nodes=nodes, cols=len(cols),
                         s=time.time() - t0))
        print(f"  it {it} rmp {z:.3f} lb {lb:.3f} best {best_lb:.3f} gain {ub:.4f} gamma {gamma:.4f} "
              f"cols {len(cols)} nodes {nodes} {'' if proved else 'TIMEOUT'}", flush=True)
        new = [c for g, c in found]
        # no unseen column prices out (seen columns are in the RMP already): RMP value = LP value
        converged = proved and not new
        if converged:
            best_lb = max(best_lb, z)
        if converged or not new or time.time() - t0 > time_limit or z - best_lb < 1e-6:
            return dict(lp=z if converged else None, rmp_last=z, lb=best_lb, lb_int=math.ceil(best_lb - 1e-6),
                        iters=it, cols=len(cols), converged=converged, secs=time.time() - t0, hist=hist,
                        n_unique=len(yu), support=[list(cols[i]) for i in np.flatnonzero(w > 1e-6)],
                        w=[float(v) for v in w[w > 1e-6]])
        for c in new:
            seen.add(col_key(cover(XP, c), cover(XZ, c)))
            cols.append(c)
        covP = np.vstack([covP, np.stack([cover(XP, c) for c in new])])
        covZ = np.vstack([covZ, np.stack([cover(XZ, c) for c in new])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--out", default="results/x9")
    ap.add_argument("--time-limit", type=float, default=3600)
    ap.add_argument("--price-limit", type=float, default=300)
    ap.add_argument("--disagg", action="store_true", help="also zeta_i >= w_k per generated column (stronger)")
    a = ap.parse_args()
    ds, K = [(d, k) for d in CP4IM for k in KS][a.index]
    X, y = D.load_dat(f"data/cp4im/{ds}.dat")
    print(ds, K, X.shape, flush=True)
    res = run(X, y, K, a.time_limit, a.price_limit, disagg=a.disagg)
    res.update(dataset=ds, K=K, N=int(len(y)), m=int(X.shape[1]), disagg=a.disagg)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"{ds}_K{K}{'_d' if a.disagg else ''}.json"), "w"))
    print(ds, K, "LB", res["lb"], "->", res["lb_int"], "converged", res["converged"], flush=True)


if __name__ == "__main__":
    main()
