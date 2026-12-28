#!/usr/bin/env python3
"""X7: test Proposition 4 on MDL-scored probabilistic rule lists (Aoga et al., DS 2018).

Per dataset (13 CP4IM + car), on the full data, K = 5 rule slots, score = omegaps_relax.mdl:
  greedy-t   PRL-greedy over mined itemsets (1-3 items, support >= t, t in {0.05, 0.10})
  bb-t       PRL branch-and-bound over the same candidates, 600 s, greedy list as first incumbent
  ls         local search on the refitted score from a random list, 60 s, seeds 0-9
  lifted     gradient on the lifted F(theta, q) (1000 epochs), T1 rounding at fixed q, refit q
             [checks L(w) <= F(w, q) <= F(theta, q)], then polish on the refitted score
             (descent), then ILS until 60 s in total; seeds 0-9
  greedy+ls  local search from the greedy-0.10 list, 60 s
  lsc-t      local search restricted to the greedy/B&B candidates of threshold t (audit A9), random
             start, seeds 0-9, 60 s including the mining time; greedy+lsc-t: the same from greedy-t
Each line reports data and model bits and seconds.

  python relax/x7_mdl.py --index 0 --out results/x7       # 14 datasets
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
from omegaps_relax import mdl as M  # noqa: E402

DATASETS = [("cp4im", d) for d in ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb",
                                    "spli", "ttt", "vote", "zoo"]] + [("x6", "car")]
K = 5


def rules_of(A, S):
    return [np.flatnonzero(A[r]).tolist() for r in range(len(S)) if S[r]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--out", default="results/x7")
    ap.add_argument("--budget", type=float, default=60.0)
    ap.add_argument("--bb-time", type=float, default=600.0)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(1)
    src, ds = DATASETS[a.index]
    X, y = D.load_dat(f"data/{src}/{ds}.dat")
    cd = M.Coder(X, y)
    out = os.path.join(a.out, f"{ds}.jsonl")
    os.makedirs(a.out, exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {(d["method"], d.get("seed")) for d in map(json.loads, open(out))}

    def emit(**row):
        row.update(dataset=ds, N=cd.N, m=cd.m, K=K, empty_bits=float(M.hbits(cd.N, cd.y.sum())))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(ds, row["method"], row.get("seed"), round(row["bits"], 1), f"{row['secs']:.1f}s", flush=True)

    greedy_start = None
    for theta in (0.05, 0.10):
        t0 = time.time()
        cands = M.mine(X, theta, 3)
        mine_s = time.time() - t0
        g_rules, g_cost = M.greedy(cd, cands, K)
        A, S = M.rules_to_model(g_rules, cd.m, K)
        assert abs(cd.score(A, S) - g_cost) < 1e-6, (cd.score(A, S), g_cost)
        if theta == 0.10:
            greedy_start = (A, S)
        if (f"greedy-{theta}", None) not in done:
            d_, m_ = cd.score(A, S, parts=True)
            emit(method=f"greedy-{theta}", seed=None, bits=g_cost, data_bits=d_, model_bits=m_, rules=g_rules,
                 n_cands=len(cands), secs=time.time() - t0, mine_s=mine_s)
        if (f"bb-{theta}", None) not in done:
            t1 = time.time()
            b_rules, b_cost, proved, nodes = M.branch_bound(cd, cands, K, a.bb_time, incumbent=(g_rules, g_cost))
            A, S = M.rules_to_model(b_rules, cd.m, K)
            assert abs(cd.score(A, S) - b_cost) < 1e-6
            d_, m_ = cd.score(A, S, parts=True)
            emit(method=f"bb-{theta}", seed=None, bits=b_cost, data_bits=d_, model_bits=m_, rules=b_rules,
                 proved=proved, nodes=nodes, n_cands=len(cands), secs=time.time() - t1 + mine_s)
        # audit A9: local search over the SAME candidates (mining time charged to its budget)
        starts = [(f"greedy+lsc-{theta}", None)] + [(f"lsc-{theta}", s) for s in range(a.seeds)]
        for meth, seed in starts:
            if (meth, seed) in done:
                continue
            t1 = time.time()
            ls = M.CandLocalSearch(cd, K, np.random.default_rng(0 if seed is None else seed), cands)
            A0, S0 = M.rules_to_model(g_rules, cd.m, K) if seed is None else ls.random_list()
            A, S, v, trace, it = ls.run(A0, S0, max(0.0, a.budget - mine_s))
            assert ls.in_cands(A, S) and abs(cd.score(A, S) - v) < 1e-6
            d_, m_ = cd.score(A, S, parts=True)
            emit(method=meth, seed=seed, bits=v, data_bits=d_, model_bits=m_, rules=rules_of(A, S),
                 n_cands=len(cands), trace=[(mine_s + s_, b_) for s_, b_ in trace], iters=it,
                 secs=time.time() - t1 + mine_s, mine_s=mine_s)
    if ("greedy+ls", None) not in done:
        t0 = time.time()
        ls = M.LocalSearch(cd, K, np.random.default_rng(0))
        A, S, v, trace, it = ls.run(*greedy_start, a.budget)
        d_, m_ = cd.score(A, S, parts=True)
        emit(method="greedy+ls", seed=None, bits=v, data_bits=d_, model_bits=m_, rules=rules_of(A, S),
             trace=trace, iters=it, secs=time.time() - t0)
    for seed in range(a.seeds):
        if ("ls", seed) not in done:
            t0 = time.time()
            rng = np.random.default_rng(seed)
            ls = M.LocalSearch(cd, K, rng)
            A, S, v, trace, it = ls.run(*M.random_list(cd, K, rng), a.budget)
            d_, m_ = cd.score(A, S, parts=True)
            emit(method="ls", seed=seed, bits=v, data_bits=d_, model_bits=m_, rules=rules_of(A, S),
                 trace=trace, iters=it, secs=time.time() - t0)
        if ("lifted", seed) not in done:
            t0 = time.time()
            th, q, F_theta = M.lifted_fit(cd, K, seed)
            fit_s = time.time() - t0
            A, S, f0, f1 = M.round_t1_fixed_q(cd, th, q)
            refit = cd.score(A, S)
            assert refit <= f1 + 1e-6 and f1 <= f0 + 1e-6 * max(1, f0), (refit, f1, f0)
            round_s = time.time() - t0
            ls = M.LocalSearch(cd, K, np.random.default_rng(seed))
            Ap, Sp, pol = ls.descend(A, S, refit, swaps=False, perms=False)   # 1-flip polish (refitted)
            polish_s = time.time() - t0
            Ab, Sb, v, trace, it = ls.run(Ap, Sp, max(0.0, a.budget - polish_s))
            d_, m_ = cd.score(Ab, Sb, parts=True)
            emit(method="lifted", seed=seed, F_theta=F_theta, F_round=f1, refit_bits=refit, polish_bits=pol,
                 bits=v, data_bits=d_, model_bits=m_, rules=rules_of(Ab, Sb), fit_s=fit_s, round_s=round_s,
                 polish_s=polish_s, trace=[(polish_s + s, b) for s, b in trace], iters=it, secs=time.time() - t0)


if __name__ == "__main__":
    main()
