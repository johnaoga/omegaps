#!/usr/bin/env python3
"""E4 theory: how far must the best k-term DNF stay from an m-of-n concept?

Setting of E4: x uniform on {0,1}^d, target f(x) = [x_J has >= m ones], |J| = n, label noise eta.
For any classifier g, test error = eta + (1 - 2 eta) * delta(g, f), with delta the probability of
disagreement under the uniform distribution. One alpha-gate represents f exactly (delta = 0).

Proposition 1 (size). Every DNF equivalent to f has at least C(n, m) terms.
  A point x with exactly m ones in J (and anything outside J) is true; a term T covering it can
  only contain positive J-literals from x's ones. If T had fewer than m of them, flipping one of
  x's ones that T does not mention gives a false point T still covers. So T's positive J-literals
  are exactly x's ones on J, and different minimal true points need different terms.

Proposition 2 (approximation). For every DNF g with k terms,
      delta(g, f) >= max(0, C(n, m) - k) / ((n - m + 1) * 2^n).
  Let A be the true points with exactly m ones in J that g covers, B the false points with m - 1
  ones that g covers. A point of A covered by a term with < m positive J-literals has a neighbour
  in B (drop one of its ones the term does not mention: still covered, now false). The other
  points of A need a term with exactly their m ones, and such a term covers a set of mass 2^-n
  inside the m-slice, so they have mass <= k 2^-n. Each point of B has n - m + 1 neighbours in the
  m-slice. Hence mu(A) - k 2^-n <= (n - m + 1) mu(B), and
      delta >= (C(n,m) 2^-n - mu(A)) + mu(B) >= (C(n,m) 2^-n - k 2^-n) / (n - m + 1)
  (the minimum over mu(A) is at mu(A) = C(n,m) 2^-n, as 1/(n-m+1) <= 1).
  It is 0 when C(n, m) <= k: with k = 20 that is every m for n = 6 (C(6, 3) = 20), and m in {1, n-1, n}
  for n = 10 and 14. It is small when m is near 1 or n, where C(n, m) 2^-n is tiny, matching the
  extremes of E4, and it peaks near m = n/2. For n = 6 an exact 20-term DNF exists, so any gap E4
  shows there comes from learning, not from what a DNF can represent.

The bound is not tight; the script brackets the population optimum from above with the best k-term
DNF that search finds on the full cube {0,1}^n (each point once = the exact uniform distribution):
exact relaxation, T1, polish_plus and 30 s of iterated local search, best of 3 seeds.

  python relax/analysis/e4_theory.py ub --n 10 --m 5 --out results/e4t/ub.jsonl    # one (n, m)
  python relax/analysis/e4_theory.py report --results results --out results/summary
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

KS = (1, 2, 5, 10, 20)
NS = (6, 10, 14)


def lower_bound(n, m, k):
    return max(0, math.comb(n, m) - k) / ((n - m + 1) * 2 ** n)


def pos_rate(n, m):
    return sum(math.comb(n, j) for j in range(m, n + 1)) / 2 ** n


def cube(n):
    X = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.uint8)
    return X


def compute_ub(n, m, ks, seeds, ils_s):
    import torch
    from omegaps_relax import search as SR
    from omegaps_relax import tasks as T
    from omegaps_relax import train as TR
    torch.set_num_threads(1)
    X = cube(n)
    y = (X.sum(1) >= m).astype(np.uint8)
    out = []
    for k in ks:
        if math.comb(n, m) <= k:
            out.append(dict(n=n, m=m, k=k, ub=0.0, exact_dnf=True))
            continue
        best = min(y.mean(), 1 - y.mean()) * len(y)  # a constant predictor
        spec = T.Spec("cl", n, k=k)
        for s in range(seeds):
            th, _ = TR.fit(spec, X, y, seed=s, epochs=1000, lr=0.1, param="logit", init="prototype", item_scale=0.3)
            w, _, _ = TR.round_t1(spec, th, X, y, check=False)
            w, cur, _, _ = SR.ils(spec, w, X, y, budget_s=ils_s, seed=s)
            best = min(best, cur)
        out.append(dict(n=n, m=m, k=k, ub=best / len(y), exact_dnf=False))
    return out


def report(results, outdir):
    import pandas as pd
    rows = []
    ub = {}
    for f in glob.glob(os.path.join(results, "e4t", "*.jsonl")):
        for ln in open(f):
            d = json.loads(ln)
            ub[(d["n"], d["m"], d["k"])] = d["ub"]
    e4 = []
    for f in glob.glob(os.path.join(results, "e4", "*.jsonl")):
        for ln in open(f):
            d = json.loads(ln)
            if "test_error" in d:
                e4.append(d)
    e4 = pd.DataFrame(e4)
    for n in NS:
        for m in range(1, n + 1):
            r = dict(n=n, m=m, C=math.comb(n, m), pos_rate=pos_rate(n, m),
                     lb_k20=lower_bound(n, m, 20), ub_k20=ub.get((n, m, 20)))
            if len(e4):
                sub = e4[(e4.n == n) & (e4.m == m)]
                for eta in sorted(sub.noise.unique()):
                    s2 = sub[sub.noise == eta]
                    mean = s2.groupby("learner").test_error.mean()
                    dnf = mean[[c for c in mean.index if c.startswith("dnf")]].min()
                    alpha = mean.get("alpha-k1")
                    # disagreement with f implied by a test error at noise eta
                    r[f"dnf_delta_eta{eta}"] = (dnf - eta) / (1 - 2 * eta)
                    r[f"alpha_delta_eta{eta}"] = (alpha - eta) / (1 - 2 * eta) if alpha is not None else None
            rows.append(r)
    df = pd.DataFrame(rows)
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "e4_theory.csv"), index=False)
    lines = ["## E4 theory — lower bound, best DNF found on the exact distribution, and E4's learned DNFs",
             "",
             "delta = probability of disagreeing with the m-of-n target (uniform inputs). LB: Proposition 2 "
             "with k = 20; UB: best 20-term DNF found by search on the full cube; E4: best learned DNF "
             "(min over k of the mean test error), converted to delta as (err - eta)/(1 - 2 eta).",
             "",
             "| n | m | C(n,m) | P(f=1) | LB (k=20) | best DNF found (k=20) | E4 DNF, eta=0 | E4 alpha-gate, eta=0 |",
             "| --: | --: | --: | --: | --: | --: | --: | --: |"]
    for r in rows:
        f = lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"  # noqa: E731
        lines.append(f"| {r['n']} | {r['m']} | {r['C']} | {r['pos_rate']:.3f} | {f(r['lb_k20'])} | {f(r['ub_k20'])} | "
                     f"{f(r.get('dnf_delta_eta0.0'))} | {f(r.get('alpha_delta_eta0.0'))} |")
    open(os.path.join(outdir, "E4_theory.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["ub", "report"])
    ap.add_argument("--n", type=int)
    ap.add_argument("--m", type=int)
    ap.add_argument("--index", type=int, help="ub: index into all (n, m) pairs instead of --n/--m")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ils", type=float, default=30.0)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "ub":
        pairs = [(n, m) for n in NS for m in range(1, n + 1)]
        n, m = pairs[a.index] if a.index is not None else (a.n, a.m)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        for r in compute_ub(n, m, KS, a.seeds, a.ils):
            r.update(lb=lower_bound(n, m, r["k"]), C=math.comb(n, m))
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
    else:
        report(a.results, a.out)


if __name__ == "__main__":
    main()
