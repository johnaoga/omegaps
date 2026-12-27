#!/usr/bin/env python3
"""X5 summary: E4 rerun with local search for both the DNFs and the alpha-gate (results/x5), against
E4 (gradient alpha-gate, E4's DNFs: reports/summary/e4_planted.csv) and E4T (best DNF on the cube).

  python relax/analysis/x5_summary.py --results results/x5 --e4 reports/summary/e4_planted.csv \
      --e4t reports/summary/e4_theory.csv --out reports/summary
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from xstats import table  # noqa: E402


def band(r):
    q = r["m"] / r["n"]
    return "<=.25" if q <= .25 else ".25-.5" if q <= .5 else ".5-.75" if q <= .75 else ".75-<1" if q < 1 else "=1 (AND)"


def gaps(P):
    """Per (n, m, noise, seed): alpha-gate test error, best DNF test error (min over k)."""
    a = P[P.learner == "alpha-k1"].set_index(["n", "m", "noise", "seed"])["test_error"]
    d = P[P.learner.str.startswith("dnf")].groupby(["n", "m", "noise", "seed"])["test_error"].min()
    G = pd.concat([a.rename("alpha"), d.rename("best_dnf")], axis=1).dropna().reset_index()
    G["band"] = G.apply(band, axis=1)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/x5")
    ap.add_argument("--e4", default="reports/summary/e4_planted.csv")
    ap.add_argument("--e4t", default="reports/summary/e4_theory.csv")
    ap.add_argument("--eq", default="results/x5eq", help="alpha-only rerun at E4's time (15 restarts x 10 s)")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    rows = [json.loads(ln) for f in glob.glob(os.path.join(a.results, "planted", "*.jsonl")) for ln in open(f)]
    P = pd.DataFrame(rows)
    E = pd.read_csv(a.e4)
    P.drop(columns=["J", "items"], errors="ignore").to_csv(os.path.join(a.out, "x5_planted.csv"), index=False)
    md = ["# X5: representation or search? E4 with local search for both DNFs and α-gates", "",
          f"{len(P)} runs: {P.groupby(['n', 'm', 'noise']).ngroups} configurations × 5 seeds × "
          "(α-gate k = 1, DNF k ∈ {1, 2, 5, 10, 20}); each the best of 3 local-search restarts at 20 s "
          "(Rust, all moves, random start) on the E4 data (same generator, same draws).", ""]
    # recovery
    al = P[P.learner == "alpha-k1"]
    e4a = E[E.learner == "alpha-k1"]
    EQ = pd.DataFrame([json.loads(ln) for f in glob.glob(os.path.join(a.eq, "planted", "*.jsonl")) for ln in open(f)])
    parts = [al.groupby(["n", "noise"])["recovered"].mean().rename("X5 LS 3×20 s")]
    parts_m = [al.groupby(["n", "m"])["recovered"].mean().rename("X5 LS 3×20 s")]
    if len(EQ):
        parts.append(EQ.groupby(["n", "noise"])["recovered"].mean().rename("X5 LS 15×10 s"))
        parts_m.append(EQ.groupby(["n", "m"])["recovered"].mean().rename("X5 LS 15×10 s"))
    rec = pd.concat(parts + [e4a.groupby(["n", "noise"])["recovered"].mean().rename("E4 gradient (15 restarts, ~150 s)")],
                    axis=1).reset_index()
    md += ["## Recovery of the planted (J, m) by one α-gate", "",
           "E4 used 15 gradient restarts (median 151 s per configuration); X5 first ran 3 local-search restarts × 20 s, "
           "then an equal-time rerun with 15 restarts × 10 s.", "", table(rec, ".3f"), ""]
    if len(EQ):
        G_eq = EQ.set_index(["n", "m", "noise", "seed"])["test_error"].rename("alpha_eq")
        md += [f"Overall recovery: X5 3×20 s {al.recovered.mean():.3f}, X5 15×10 s {EQ.recovered.mean():.3f}, "
               f"E4 gradient {e4a.recovered.mean():.3f}.", ""]
    rb = pd.concat(parts_m + [e4a.groupby(["n", "m"])["recovered"].mean().rename("E4 gradient")], axis=1).reset_index()
    md += ["By (n, m), all noise levels:", "", table(rb, ".2f"), ""]
    # gaps
    G5, G4 = gaps(P), gaps(E)
    t = pd.concat([G5.groupby(["noise", "band"])[["alpha", "best_dnf"]].mean().add_prefix("X5 "),
                   G4.groupby(["noise", "band"])[["alpha", "best_dnf"]].mean().add_prefix("E4 ")], axis=1)
    t["X5 gap"] = t["X5 alpha"] - t["X5 best_dnf"]
    t["E4 gap"] = t["E4 alpha"] - t["E4 best_dnf"]
    md += ["## Mean test error, α-gate and best DNF (min over k), by noise and m/n band (negative gap = α better)", "",
           table(t.reset_index(), ".4f"), ""]
    # balanced bands, by n
    bal = G5[G5.band.isin([".25-.5", ".5-.75"])].groupby("n")[["alpha", "best_dnf"]].mean()
    bal4 = G4[G4.band.isin([".25-.5", ".5-.75"])].groupby("n")[["alpha", "best_dnf"]].mean()
    bb = pd.concat([bal.add_prefix("X5 "), bal4.add_prefix("E4 ")], axis=1)
    bb["X5 gap"] = bb["X5 alpha"] - bb["X5 best_dnf"]
    bb["E4 gap"] = bb["E4 alpha"] - bb["E4 best_dnf"]
    if len(EQ):
        EQ["band"] = EQ.apply(band, axis=1)
        bb["X5 alpha 15×10 s"] = EQ[EQ.band.isin([".25-.5", ".5-.75"])].groupby("n")["test_error"].mean()
        bb["X5 gap 15×10 s"] = bb["X5 alpha 15×10 s"] - bb["X5 best_dnf"]
    md += ["## Balanced concepts (0.25 < m/n <= 0.75), by n: how much of the gap remains with local search", "",
           table(bb.reset_index(), ".4f"), ""]
    # delta (eta = 0) vs bounds
    T = pd.read_csv(a.e4t)
    z5 = G5[G5.noise == 0].groupby(["n", "m"])[["alpha", "best_dnf"]].mean().add_prefix("X5 ")
    cube = []
    for f in glob.glob(os.path.join(a.results, "cube", "*.json")):
        d = json.load(open(f))
        cube.append(dict(n=d["n"], m=d["m"], cube_ls_k20=d["ub_ls"]))
    C = pd.DataFrame(cube).set_index(["n", "m"]) if cube else pd.DataFrame()
    D = T.set_index(["n", "m"])[["C", "lb_k20", "ub_k20", "dnf_delta_eta0.0", "alpha_delta_eta0.0"]].rename(
        columns={"ub_k20": "E4T cube best", "dnf_delta_eta0.0": "E4 DNF", "alpha_delta_eta0.0": "E4 α"})
    D = D.join(C, how="left").join(z5, how="left").reset_index()
    md += ["## Noise-free disagreement δ with the target: lower bound, best 20-term DNF on the full cube "
           "(E4T search vs X5 local search, best of 5 × 300 s), learned DNF and α-gate (E4 gradient vs X5 local search)",
           "", table(D, ".4f"), ""]
    if "cube_ls_k20" in D:
        n6 = D[D.n == 6]
        md += [f"n = 6: the best 20-term DNF found on the cube has δ = {n6['cube_ls_k20'].max():.4f} at most "
               f"(C(6, m) ≤ 20, so an exact DNF exists); X5's learned DNFs reach mean test error "
               f"{n6['X5 best_dnf'].mean():.4f} against E4's {n6['E4 DNF'].mean():.4f}.", ""]
    open(os.path.join(a.out, "X5.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
