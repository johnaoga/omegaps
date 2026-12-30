#!/usr/bin/env python3
"""F13: our CL itemset search from the empty model, at k = L under the total-literal limit L (F12's setting).

F12 found that at k = L our search fails from a random start: many short patterns cover every row (the
all-positive plateau) and under a full total cap the walk cannot specialise. The empty model (every pattern
switched off and empty, all rows predicted negative) needs no code change: patterns are added and grown by
the ordinary moves, within the cap. Pilot (pilot_empty_start.csv, 6 sets x L in {20, 50} x 2 seeds, 20 s):
better than the 150 s random start in all 12 cases (spli L = 50: 192 against 692).

  13 CP4IM sets x L in {5, 10, 15, 20, 30, 50} x seeds 0-9, CL, k = L, --max-total L, full data, one core;
  two arms, 150 s each: ils (iterated local search, `--moves full`) and hybrid (F5 portfolio, `--hybrid`).
  780 jobs. The improvement trace is kept, so the error at any time is known: reported at 2 s (BRCG's median
  time is 2.2 s), 20 s (the pilot) and 150 s, and at BRCG's own time in each (dataset, L) cell.
  Compared with F12 (BRCG; ours at k = L from random; ours with the best k in {2, 3, 5, 8, 10}) and F10.

  kbest6 (the draft's TODO): k = L from the empty start as one more setting beside k in {2, 3, 5, 8, 10}
  (random starts, the F5 portfolio, as F12's kbest); the budget split equally over the settings, the best
  training error kept. Budgets 150 s, 2 s, and BRCG's own time in each cell (as F14). 780 jobs.

  python relax/f13_empty.py run --index 0
  python relax/f13_empty.py kbest6 --index 0
  python relax/f13_empty.py summary --f10 results/f10 --f12 results/f12
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
LIMITS = (5, 10, 15, 20, 30, 50)
ARMS = {"ils": [], "hybrid": ["--hybrid"]}
CHECK_S = (2.0, 20.0, 150.0)


def jobs():
    return [dict(dataset=d, L=L, seed=s) for d in CP4IM for L in LIMITS for s in range(10)]


def n_items(path):
    """Number of items m, read from the .dat file (one transaction per line: label first, then items)."""
    from omegaps_relax import data as D

    return D.load_dat(path)[0].shape[1]


def err_at(trace, t):
    """Best training error found by time t (trace: [seconds, objective, errors] at each new best)."""
    e = [r[-1] for r in trace if r[0] <= t]  # entries end with the errors: [s, obj, err] or [s, err]
    return min(e) if e else None


def run(a):
    from omegaps_relax import ls as LS

    J = jobs()
    od = os.path.join(a.out, "runs")
    os.makedirs(od, exist_ok=True)
    for i in a.index:
        out = os.path.join(od, f"{i}.jsonl")
        done = set()
        if os.path.exists(out):
            done = {json.loads(l)["arm"] for l in open(out)}
        j = J[i]
        data = os.path.join(a.data_dir, j["dataset"] + ".dat")
        m = n_items(data)
        with tempfile.TemporaryDirectory(prefix="f13_") as td:
            start = os.path.join(td, "empty.json")
            json.dump({"A": [[0] * m for _ in range(j["L"])], "S": [0] * j["L"]}, open(start, "w"))
            for arm, extra in ARMS.items():
                if arm in done:
                    continue
                o = os.path.join(td, "out.json")
                cmd = [LS.BIN, "--data", data, "--task", "cl", "--k", str(j["L"]), "--max-total", str(j["L"]),
                       "--moves", "full", "--start", start, "--budget", str(150.0 * a.budget_scale),
                       "--seed", str(j["seed"]), "--out", o] + extra
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=150.0 * a.budget_scale + 120)
                r = json.load(open(o))
                lits = sum(len(v) for v in r["model"]["items"])
                assert lits <= j["L"] and r["literals"] <= j["L"]
                res = dict(j, job=i, arm=arm, method=f"empty-{arm}", start_err=r["start_err"],
                           train_err=r["best_err"], literals=lits, on=int(sum(r["model"]["S"])),
                           best_s=r["best_s"], total_s=r["total_s"], iters=r["iters"],
                           trace=[[round(s, 4), e] for s, _, e in r["trace"]],
                           **{f"err_{int(t)}s": err_at(r["trace"], t) for t in CHECK_S})
                with open(out, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print(json.dumps({k: v for k, v in res.items() if k != "trace"}), flush=True)


KS = (2, 3, 5, 8, 10)


def run_kbest6(a):
    import math

    from omegaps_relax import ls as LS

    J = jobs()
    T = {}
    for p in glob.glob(os.path.join(a.f12, "runs", "*.json")):
        r = json.load(open(p))
        T[(r["dataset"], r["L"])] = r["total_s"]
    od = os.path.join(a.out, "kbest6")
    os.makedirs(od, exist_ok=True)
    for i in a.index:
        out = os.path.join(od, f"{i}.jsonl")
        done = {json.loads(l)["budget_kind"] for l in open(out)} if os.path.exists(out) else set()
        j = J[i]
        L = j["L"]
        data = os.path.join(a.data_dir, j["dataset"] + ".dat")
        m = n_items(data)
        settings = [(k, "random") for k in KS if k <= L] + [(L, "empty")]
        for kind, b in (("150s", 150.0), ("2s", 2.0), ("brcg", math.ceil(T[(j["dataset"], L)] * 10) / 10)):
            if kind in done:
                continue
            per = []
            with tempfile.TemporaryDirectory(prefix="f13k_") as td:
                empty = os.path.join(td, "empty.json")
                json.dump({"A": [[0] * m for _ in range(L)], "S": [0] * L}, open(empty, "w"))
                for k, st in settings:
                    o = os.path.join(td, "out.json")
                    cmd = [LS.BIN, "--data", data, "--task", "cl", "--k", str(k), "--max-total", str(L), "--moves", "full",
                           "--start", empty if st == "empty" else "random",
                           "--budget", str(b * a.budget_scale / len(settings)), "--seed", str(j["seed"]), "--out", o]
                    cmd += [] if st == "empty" else ["--hybrid"]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=b * a.budget_scale + 120)
                    r = json.load(open(o))
                    lits = sum(len(v) for v in r["model"]["items"])
                    assert lits <= L
                    per.append(dict(k=k, start=st, train_err=r["best_err"], literals=lits))
            bst = min(per, key=lambda q: (q["train_err"], q["literals"]))
            res = dict(j, job=i, method="itemsets-kbest6", budget_kind=kind, budget=b, train_err=bst["train_err"],
                       literals=bst["literals"], best_k=bst["k"], best_start=bst["start"], per=per)
            with open(out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(json.dumps({k: v for k, v in res.items() if k != "per"}), flush=True)


def _sign(w, l_):
    from scipy.stats import binomtest

    return binomtest(w, w + l_, 0.5).pvalue if w + l_ else 1.0


def summary(a):
    import pandas as pd

    R = [json.loads(l) for p in glob.glob(os.path.join(a.out, "runs", "*.jsonl")) for l in open(p)]
    E = pd.DataFrame(R)
    B = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(a.f12, "runs", "*.json"))])
    B = B.set_index(["dataset", "L"])
    # our error at BRCG's own time, per run
    E["err_brcg_t"] = [err_at(t, B.loc[(d, L), "total_s"]) for t, d, L in zip(E.trace, E.dataset, E.L)]
    F = []
    for sub, meth in (("ours", "itemsets-kL"), ("kbest", "itemsets-kbest")):
        O = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(a.f12, sub, "*.json"))])
        if len(O):
            F.append(O.assign(method=meth)[["dataset", "L", "seed", "method", "train_err", "literals"]])
    F10 = pd.DataFrame([json.loads(l) for p in glob.glob(os.path.join(a.f10, "runs", "*.jsonl")) for l in open(p)])
    if len(F10):
        F.append(F10[["dataset", "L", "seed", "method", "train_err", "literals"]])
    F = pd.concat(F) if F else pd.DataFrame(columns=["dataset", "L", "seed", "method", "train_err"])
    n = len(E)
    md = ["# F13: our search from the empty model, at k = L under the total-literal limit L", "",
          f"{n} of {2 * len(jobs())} runs (780 jobs x 2 arms). CL, 13 CP4IM sets, k = L, --max-total L, one core, "
          "150 s per arm. Training errors; ours: median over 10 seeds. BRCG (F12): one deterministic run "
          "per cell, median time 2.2 s.", ""]
    med = lambda col, arm: E[E.arm == arm].groupby(["dataset", "L"])[col].median()  # noqa: E731
    cells = B[["train_err", "total_s"]].rename(columns={"train_err": "brcg", "total_s": "brcg_s"})
    for arm in ARMS:
        for c in ("err_2s", "err_20s", "err_150s", "err_brcg_t"):
            cells[f"{arm}_{c}"] = med(c, arm)
    for meth in ("itemsets-kL", "itemsets-kbest", "itemsets", "gates", "bx-native"):
        s = F[F.method == meth].groupby(["dataset", "L"]).train_err.median()
        if len(s):
            cells[meth] = s
    cells = cells.sort_index()
    md += ["## Against BRCG and our other arms, over the 78 (dataset, L) cells (better / equal / worse for F13)", "",
           "| F13 arm, time | reference | better | equal | worse | sign p |", "| --- | --- | --- | --- | --- | --- |"]
    rows = []
    for arm in ARMS:
        for c, lab in (("err_brcg_t", "BRCG's time"), ("err_2s", "2 s"), ("err_20s", "20 s"), ("err_150s", "150 s")):
            col = f"{arm}_{c}"
            for ref, rl in (("brcg", "BRCG"), ("itemsets-kL", "k = L, random start, 150 s"),
                            ("itemsets-kbest", "best k ≤ 10, 150 s"), ("gates", "gates k = 5 (F10), 150 s")):
                if ref not in cells or (ref != "brcg" and c in ("err_brcg_t",)):
                    continue
                s = cells[[col, ref]].dropna()
                w, t, l_ = int((s[col] < s[ref]).sum()), int((s[col] == s[ref]).sum()), int((s[col] > s[ref]).sum())
                rows.append(dict(arm=arm, time=lab, ref=rl, better=w, equal=t, worse=l_, p=_sign(w, l_)))
                md.append(f"| {arm}, {lab} | {rl} | {w} | {t} | {l_} | {_sign(w, l_):.2g} |")
    md += ["", "## ils against hybrid (per run, at 150 s)", ""]
    P = E.pivot_table(index=["dataset", "L", "seed"], columns="arm", values="err_150s")
    if {"ils", "hybrid"} <= set(P.columns):
        P = P.dropna()
        md.append(f"- ils better in {int((P.ils < P.hybrid).sum())}, equal in {int((P.ils == P.hybrid).sum())}, "
                  f"worse in {int((P.ils > P.hybrid).sum())} of {len(P)} runs.")
    md += ["", "## Median training errors per cell", "",
           cells.reset_index().to_markdown(index=False, floatfmt="g"), ""]
    md += ["Median time of the best (s), by arm and L:", "",
           E.pivot_table(index="L", columns="arm", values="best_s", aggfunc="median").round(1).to_markdown(), "",
           "Median literals used / active patterns, by arm and L:", "",
           E.pivot_table(index="L", columns="arm", values=["literals", "on"], aggfunc="median").to_markdown(), ""]
    os.makedirs(a.summary_dir, exist_ok=True)
    open(os.path.join(a.summary_dir, "F13.md"), "w").write("\n".join(md))
    E.drop(columns=["trace"]).to_csv(os.path.join(a.summary_dir, "f13_runs.csv"), index=False)
    cells.reset_index().to_csv(os.path.join(a.summary_dir, "f13_cells.csv"), index=False)
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "kbest6", "summary", "list"])
    ap.add_argument("--index", type=int, nargs="*", default=[])
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--out", default="results/f13")
    ap.add_argument("--f10", default="results/f10")
    ap.add_argument("--f12", default="results/f12")
    ap.add_argument("--summary-dir", default="reports/summary")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="testing only")
    a = ap.parse_args()
    if a.part == "list":
        print(len(jobs()))
    elif a.part == "run":
        run(a)
    elif a.part == "kbest6":
        run_kbest6(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
