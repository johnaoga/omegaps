#!/usr/bin/env python3
"""F12: the column-generation learner of Dash, Gunluk & Wei (NeurIPS 2018) as a heuristic, under F10's limits.

Boolean rules via column generation (BRCG) learns a DNF. Its master problem is the Hamming-loss LP
    min  sum_{i in P} xi_i + sum_{i in Z} sum_k a_ik w_k
    s.t. xi_i + sum_k a_ik w_k >= 1   (i in P),      sum_k deg_k w_k <= L,      0 <= w <= 1, xi >= 0
with one column per conjunction (deg_k = its literals) and the paper's hard complexity bound written as a
total-literal bound L, the limit of F10. Columns are priced by AIX360's beam search (vendored, unchanged),
the scalable pricing of the authors' own implementation, with residuals r_Z = 1, r_P = -dual and the dual of
the literal bound as the cost per literal. When no column has negative reduced cost (or the column-generation
time is used up), the restricted master is solved as an integer program over the generated columns, as in
the paper (HiGHS via scipy.optimize.milp instead of CPLEX), in the remaining time. The learned DNF is scored
by its 0-1 training errors, as our search is. Start: the empty and all single-item conjunctions (as AIX360).

  13 CP4IM sets x L in {5, 10, 15, 20, 30, 50}, CL, full data, one core, 150 s (2/3 for column generation):
  deterministic, one run each; 78 jobs. Compared with F10 (our search, BoolXAI) and with
  ours-kL: our itemset search (F5 portfolio) with k = L patterns under --max-total L, which is exactly
  BRCG's language (every DNF with at most L literals); 10 seeds x 150 s, 780 jobs (F10's itemsets have k = 5).
  It fails for large k: from a random start, many short patterns cover every row (the all-positive plateau,
  no single move changes the error), and under a full total cap the walk cannot specialise. So also
  ours-kbest: the same 150 s split over k in {2, 3, 5, 8, 10} (k <= L), 30 s each, best training error kept,
  so our search also chooses its number of terms; 10 seeds, 780 jobs.

  python relax/f12_brcg.py run --index 0
  python relax/f12_brcg.py summary --f10 results/f10
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
LIMITS = (5, 10, 15, 20, 30, 50)
BUDGETS = (150.0,)


def jobs():
    return [dict(dataset=d, L=L, budget=b) for b in BUDGETS for d in CP4IM for L in LIMITS]


def ours_jobs():
    return [dict(dataset=d, L=L, seed=s) for d in CP4IM for L in LIMITS for s in range(10)]


KS = (2, 3, 5, 8, 10)


def run_kbest(a):
    from omegaps_relax import ls as LS

    J = ours_jobs()
    od = os.path.join(a.out, "kbest")
    os.makedirs(od, exist_ok=True)
    for i in a.index:
        out = os.path.join(od, f"{i}.json")
        if os.path.exists(out):
            continue
        j = J[i]
        ks = [k for k in KS if k <= j["L"]]
        per = []
        for k in ks:
            r = LS.run_ls(os.path.join(a.data_dir, j["dataset"] + ".dat"), "cl", k=k, soft=False, moves="full",
                          start="random", budget=150.0 / len(ks) * a.budget_scale, seed=j["seed"],
                          extra_args=("--max-total", str(j["L"]), "--hybrid"))
            lits = sum(len(v) for v in r["model"]["items"])
            assert lits <= j["L"]
            per.append(dict(k=k, train_err=r["best_err"], literals=lits, total_s=r["total_s"]))
        b = min(per, key=lambda q: (q["train_err"], q["literals"]))
        res = dict(j, job=i, method="itemsets-kbest", train_err=b["train_err"], literals=b["literals"], best_k=b["k"],
                   per_k=per, total_s=sum(q["total_s"] for q in per))
        json.dump(res, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
        print(json.dumps({k: v for k, v in res.items() if k != "per_k"}), flush=True)


def run_ours(a):
    from omegaps_relax import ls as LS

    J = ours_jobs()
    od = os.path.join(a.out, "ours")
    os.makedirs(od, exist_ok=True)
    for i in a.index:
        out = os.path.join(od, f"{i}.json")
        if os.path.exists(out):
            continue
        j = J[i]
        r = LS.run_ls(os.path.join(a.data_dir, j["dataset"] + ".dat"), "cl", k=j["L"], soft=False, moves="full",
                      start="random", budget=150.0 * a.budget_scale, seed=j["seed"],
                      extra_args=("--max-total", str(j["L"]), "--hybrid"))
        lits = sum(len(v) for v in r["model"]["items"])
        assert lits <= j["L"]
        res = dict(j, job=i, method="itemsets-kL", train_err=r["best_err"], literals=lits,
                   n_terms=int(sum(1 for v, on in zip(r["model"]["items"], r["model"]["S"]) if on)),
                   best_s=r["best_s"], total_s=r["total_s"])
        json.dump(res, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
        print(json.dumps(res), flush=True)


def _lp(A, P, Z, deg, L, integral=False, time_limit=None):
    """The (restricted) master over columns A. Returns (w, xi-free objective, duals y_P, mu) or w for the IP."""
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp
    from scipy.sparse import csr_matrix, hstack, identity, vstack

    nc, nP = A.shape[1], len(P)
    c = np.concatenate([A[Z].sum(0).astype(float), np.ones(nP)])
    cover = hstack([csr_matrix(A[P].astype(float)), identity(nP, format="csr")])  # >= 1
    lit = csr_matrix(np.concatenate([deg.astype(float), np.zeros(nP)])[None, :])  # <= L
    if not integral:
        r = linprog(c, A_ub=vstack([-cover, lit]).tocsr(), b_ub=np.concatenate([-np.ones(nP), [L]]),
                    bounds=[(0, 1)] * nc + [(0, None)] * nP, method="highs")
        assert r.status == 0, r.message
        m = r.ineqlin.marginals
        return r.x[:nc], r.fun, -m[:nP], -m[nP]
    cons = [LinearConstraint(cover, lb=np.ones(nP), ub=np.inf), LinearConstraint(lit, lb=-np.inf, ub=L)]
    r = milp(c, constraints=cons, integrality=np.concatenate([np.ones(nc), np.zeros(nP)]),
             bounds=Bounds(np.zeros(nc + nP), np.concatenate([np.ones(nc), np.full(nP, np.inf)])),
             options=dict(time_limit=max(time_limit, 1.0), disp=False))
    if r.x is None:  # no feasible point found in time: the empty DNF (predict 0) is feasible
        return np.zeros(nc), dict(status=int(r.status), message=r.message, fallback=True)
    return np.round(r.x[:nc]), dict(status=int(r.status), message=r.message, fallback=False,
                                    gap=getattr(r, "mip_gap", None), obj=float(r.fun))


def brcg(X, y, L, budget, K=10, Dmax=10, B=5, eps=1e-6, cg_share=2 / 3):
    import pandas as pd

    from third_party.aix360_beam_search import beam_search

    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.int64)
    y = np.asarray(y).astype(bool)
    n, m = X.shape
    P, Z = np.where(y)[0], np.where(~y)[0]
    # AIX360's feature labels (feature, operation, value); each item is its own feature, so a clause never
    # repeats it and no other literal is dropped as redundant
    Xdf = pd.DataFrame(X, columns=pd.MultiIndex.from_tuples([(f"i{j}", "==", "1") for j in range(m)]))
    cols = [()] + [(j,) for j in range(m)]
    A = np.hstack([np.ones((n, 1), dtype=np.int64), X])
    seen = set(cols)
    it, lp_obj, stop = 0, None, "converged"
    while True:
        w, lp_obj, yP, mu = _lp(A, P, Z, np.array([len(c) for c in cols]), L)
        if time.perf_counter() - t0 > cg_share * budget:
            stop = "time"
            break
        r = np.ones(n)
        r[P] = -yP
        deg = np.array([len(c) for c in cols])
        UB = min(float((r @ A + mu * deg).min()), 0.0)
        v, zNew, Anew = beam_search(r, Xdf, 0.0, mu, K=K, UB=UB, D=min(Dmax, L), B=B, eps=eps)
        new = []
        for q in range(len(v)):
            if v[q] < -eps:
                c = tuple(int(j) for j in np.where(zNew.iloc[:, q].values > 0.5)[0])
                if c not in seen and len(c) <= L:
                    seen.add(c)
                    new.append((c, np.asarray(Anew.iloc[:, q].values if hasattr(Anew, "iloc") else Anew[:, q])))
        if not new:
            break
        it += 1
        cols += [c for c, _ in new]
        A = np.hstack([A, np.stack([a for _, a in new], 1).astype(np.int64)])
    deg = np.array([len(c) for c in cols])
    w, info = _lp(A, P, Z, deg, L, integral=True, time_limit=budget - (time.perf_counter() - t0))
    sel = [cols[i] for i in np.where(w > 0.5)[0]]
    pred = np.zeros(n, bool)
    for c in sel:
        pred |= X[:, list(c)].all(1) if c else np.ones(n, bool)
    lits = int(sum(len(c) for c in sel))
    assert lits <= L
    # the IP's columns must reproduce A
    for i in np.where(w > 0.5)[0]:
        assert (A[:, i].astype(bool) == (X[:, list(cols[i])].all(1) if cols[i] else np.ones(n, bool))).all()
    return dict(train_err=int((pred != y).sum()), literals=lits, n_terms=len(sel), terms=[list(c) for c in sel],
                cg_iters=it, n_columns=len(cols), lp_obj=float(lp_obj), stop=stop, ip=info,
                total_s=time.perf_counter() - t0)


def run(a):
    J = jobs()
    od = os.path.join(a.out, "runs")
    os.makedirs(od, exist_ok=True)
    for i in a.index:
        out = os.path.join(od, f"{i}.json")
        if os.path.exists(out):
            continue
        j = J[i]
        X, y = D.load_source(os.path.join(a.data_dir, j["dataset"] + ".dat"))
        res = dict(j, job=i, **brcg(X, y, j["L"], j["budget"] * a.budget_scale))
        json.dump(res, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
        print(json.dumps({k: v for k, v in res.items() if k != "terms"}), flush=True)


def summary(a):
    import pandas as pd
    from scipy.stats import binomtest

    B = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(a.out, "runs", "*.json"))])
    F = pd.DataFrame([json.loads(ln) for p in glob.glob(os.path.join(a.f10, "runs", "*.jsonl")) for ln in open(p)])
    os.makedirs(a.summary_dir, exist_ok=True)
    B.drop(columns=["terms"]).to_csv(os.path.join(a.summary_dir, "f12_runs.csv"), index=False)
    for sub in ("ours", "kbest"):
        O = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(a.out, sub, "*.json"))])
        F = pd.concat([F, O[["dataset", "L", "seed", "method", "train_err", "literals"]]]) if len(O) else F
    M = F.pivot_table(index=["dataset", "L"], columns="method", values="train_err", aggfunc="median")
    md = ["# F12: Dash et al. (2018) column generation as a heuristic, under F10's literal limits", "",
          f"{len(B)} of {len(jobs())} runs. Training errors, 13 CP4IM sets, CL. BRCG: deterministic, one run; "
          "ours and BoolXAI (F10): median over 10 seeds, 150 s.", ""]
    for b, q in B.groupby("budget"):
        T = q.set_index(["dataset", "L"])[["train_err", "literals", "n_terms", "cg_iters", "stop"]]
        T = T.join(M, how="left")
        md += [f"## BRCG with {b:.0f} s", "", T.reset_index().to_markdown(index=False), ""]
        for ours in ("itemsets-kbest", "itemsets", "itemsets-kL", "gates", "bx-native"):
            if ours not in T:
                continue
            s = T[["train_err", ours]].dropna()
            w, t, l_ = int((s[ours] < s.train_err).sum()), int((s[ours] == s.train_err).sum()), \
                int((s[ours] > s.train_err).sum())
            p = binomtest(w, w + l_).pvalue if w + l_ else 1.0
            md.append(f"- {ours} (150 s, median) against BRCG ({b:.0f} s): {w} better, {t} equal, {l_} worse of "
                      f"{len(s)} (dataset, L) cells (sign test p = {p:.2g}).")
        md += ["", "Median BRCG literals per limit: " + ", ".join(
            f"L = {L}: {v:g}" for L, v in q.groupby("L").literals.median().items()), ""]
    open(os.path.join(a.summary_dir, "F12.md"), "w").write("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["run", "ours", "kbest", "summary", "list"])
    ap.add_argument("--index", type=int, nargs="*", default=[])
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--out", default="results/f12")
    ap.add_argument("--f10", default="results/f10")
    ap.add_argument("--summary-dir", default="reports/summary")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="testing only")
    a = ap.parse_args()
    if a.part == "list":
        print(len(jobs()))
    elif a.part == "run":
        run(a)
    elif a.part == "ours":
        run_ours(a)
    elif a.part == "kbest":
        run_kbest(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
