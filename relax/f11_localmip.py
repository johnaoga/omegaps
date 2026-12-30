#!/usr/bin/env python3
"""F11: Local-MIP (Lin et al., CP 2024) on the MIPs of the 65 circuits.

Local-MIP is a local-search MIP solver (https://github.com/shaowei-cai-group/Local-MIP, version 2.0.10,
MIT licence; the CP 2024 results used 1.0). It runs on the exact models Gurobi solved in X3: run_grb.py
--write-mps wrote each model and its greedy warm start (Gurobi .mst) through the license queue. Arms:
  cold   : Local-MIP from its default start, 150 s, one core, seeds 1-5   (our search's X2 budget)
  warm   : from the greedy model (as Gurobi in X3), 150 s, one core, seeds 1-5. Local-MIP needs every
           variable: the start is the greedy model completed by Gurobi (its first incumbent from the .mst,
           whose objective is checked to be the greedy error), written as .sol
  warm20 : from the greedy model, 1,200 s (Gurobi's X3 time limit, but one core), seed 1
Every solution Local-MIP writes is mapped back to a model by variable name and its training errors are
recomputed with tasks.discrete_loss; the summary reports that error, not Local-MIP's objective.
65 x 11 = 715 jobs.

  python relax/f11_localmip.py run --index 0 --mps results/f11/mps --bin /path/Local-MIP
  python relax/f11_localmip.py summary
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from x3_mip import part_a, spec_of  # noqa: E402

ARMS = [("cold", s, 150.0) for s in range(1, 6)] + [("warm", s, 150.0) for s in range(1, 6)] + [("warm20", 1, 1200.0)]


def jobs():
    return [dict(c, arm=arm, seed=s, budget=b) for c in part_a() for (arm, s, b) in ARMS]


def read_sol(path, spec):
    """Local-MIP .sol (header, then 'name value' for non-zero variables) -> model dict as in tasks.py."""
    w = {k: np.zeros(v, dtype=np.int64) for k, v in spec.shapes().items()}
    alpha = np.zeros(spec.k, dtype=np.int64) if spec.soft else None
    pat = re.compile(r"^(A|S|L|alpha)\[([0-9,]+)\]$")
    for ln in open(path):
        parts = ln.split()
        if len(parts) != 2 or parts[0] == "Variable":
            continue
        m = pat.match(parts[0])
        if not m:
            continue
        idx = tuple(int(i) for i in m.group(2).split(","))
        val = int(round(float(parts[1])))
        if m.group(1) == "alpha":
            alpha[idx[0]] = val
        else:
            w[m.group(1)][idx if len(idx) > 1 else idx[0]] = val
    if alpha is not None:
        w["alpha"] = alpha
    return w


def run(a):
    J = jobs()
    od = os.path.join(a.out, "runs")
    os.makedirs(od, exist_ok=True)
    for i in a.index:
        out = os.path.join(od, f"{i}.json")
        if os.path.exists(out):
            continue
        j = J[i]
        mps = os.path.join(a.mps, j["tag"] + ".mps")
        X, y = D.load_dat(j["data"])
        spec = spec_of(j, X.shape[1])
        with tempfile.TemporaryDirectory(prefix="lmip_") as tmp:
            sol = os.path.join(tmp, "best.sol")
            cmd = [a.bin, "-i", mps, "-t", str(j["budget"] * a.budget_scale), "-S", str(j["seed"]), "-s", sol, "-l", "1"]
            if j["arm"].startswith("warm"):
                # the greedy model completed by Gurobi (all variables); the bare .mst only if that is missing
                full = os.path.join(a.mps, j["tag"] + ".sol")
                cmd += ["-k", full if os.path.exists(full) else os.path.join(a.mps, j["tag"] + ".mst")]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=j["budget"] * a.budget_scale + 600)
            wall = time.time() - t0
            log = p.stdout + p.stderr
            m = re.findall(r"^o best objective: (\S+)", log, re.M)
            first = re.findall(r"^c \[\s*([0-9.]+)\] obj\*: (\S+)", log, re.M)
            res = dict({k: v for k, v in j.items() if k != "data"}, job=i, wall_s=wall, returncode=p.returncode,
                       lmip_obj=float(m[-1]) if m else None, n_improvements=len(first),
                       last_improvement_s=float(first[-1][0]) if first else None)
            if os.path.exists(sol):
                w = read_sol(sol, spec)
                err = T.discrete_loss(spec, w, X, y)
                res.update(found=True, train_err=int(err), check_ok=bool(m and abs(float(m[-1]) - err) < 1e-6))
            else:
                res.update(found=False, train_err=None, check_ok=None, log_tail=log[-2000:])
        json.dump(res, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
        print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}), flush=True)


def summary(a):
    import pandas as pd
    from scipy.stats import binomtest

    R = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(a.out, "runs", "*.json"))])
    os.makedirs(a.summary_dir, exist_ok=True)
    R.drop(columns=["log_tail"], errors="ignore").to_csv(os.path.join(a.summary_dir, "f11_runs.csv"), index=False)
    X3 = pd.read_csv(a.x3).set_index("tag")
    md = ["# F11: Local-MIP (Lin et al., CP 2024) on the MIPs of the 65 circuits", "",
          f"{len(R)} of {len(jobs())} runs; {int(R.found.sum())} found a feasible solution; "
          f"{int((R.check_ok == False).sum())} whose objective differs from the recomputed error.", ""]  # noqa: E712
    G = R[R.found].groupby(["tag", "arm"]).train_err.median().unstack()
    nf = R.groupby(["tag", "arm"]).found.mean().unstack()
    T_ = G.join(X3[["greedy", "grb_w", "grb_w_opt"]], how="left")
    ls = pd.read_csv(a.ls) if a.ls and os.path.exists(a.ls) else None
    if ls is not None:
        T_ = T_.join(ls.set_index("tag")[["ls_150"]], how="left")
    g150 = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(a.grb150, "*.json"))}
    if g150:  # Gurobi from greedy at our budget: 150 s, one thread (model building not counted)
        T_ = T_.join(pd.DataFrame({"grb_150": {t: r.get("obj") for t, r in g150.items()},
                                   "grb_150_check": {t: r.get("check_ok") for t, r in g150.items()}}), how="left")
    T_.rename_axis("tag").reset_index().to_csv(os.path.join(a.summary_dir, "f11_cells.csv"), index=False)
    if "grb_150" in T_:
        for ref in ("ls_150", "grb_w"):
            s = T_[["grb_150", ref]].dropna()
            w, t, l_ = int((s.grb_150 < s[ref]).sum()), int((s.grb_150 == s[ref]).sum()), int((s.grb_150 > s[ref]).sum())
            md.append(f"- Gurobi from greedy, 150 s x 1 thread, against {ref}: {w} better, {t} equal, {l_} worse of "
                      f"{len(s)}; every solution re-checked: {bool(T_.grb_150_check.dropna().all())}.")
        md.append("")
    md += ["Median training errors (Local-MIP: over its seeds; runs without a feasible solution left out). "
           "greedy and grb_w (Gurobi from greedy, 20 min, 16 threads) from X3; ls_150: our search, "
           "median of the X2-budget runs (150 s, one core).", "", T_.reset_index().to_markdown(index=False), "",
           "Share of runs with a feasible solution:", "", nf.round(2).reset_index().to_markdown(index=False), ""]
    for arm in [c for c in ("cold", "warm", "warm20") if c in G]:
        for ref in [c for c in ("ls_150", "grb_w", "grb_150", "greedy") if c in T_]:
            s = T_[[arm, ref]].dropna()
            w, t, l_ = int((s[arm] < s[ref]).sum()), int((s[arm] == s[ref]).sum()), int((s[arm] > s[ref]).sum())
            p = binomtest(w, w + l_).pvalue if w + l_ else 1.0
            md.append(f"- Local-MIP {arm} against {ref}: {w} better, {t} equal, {l_} worse of {len(s)} circuits "
                      f"(sign test p = {p:.2g}); circuits with no feasible Local-MIP solution: "
                      f"{int(T_[arm].isna().sum())}.")
    open(os.path.join(a.summary_dir, "F11.md"), "w").write("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["run", "summary", "list"])
    ap.add_argument("--index", type=int, nargs="*", default=[])
    ap.add_argument("--mps", default="results/f11/mps")
    ap.add_argument("--bin", default=os.environ.get("LOCAL_MIP", "Local-MIP"))
    ap.add_argument("--out", default="results/f11")
    ap.add_argument("--x3", default="reports/summary/x3_runs.csv")
    ap.add_argument("--ls", default="reports/summary/f11_ls150.csv", help="tag, ls_150 (our 150 s median)")
    ap.add_argument("--grb150", default="results/x3/grb150", help="Gurobi from greedy, 150 s, 1 thread")
    ap.add_argument("--summary-dir", default="reports/summary")
    ap.add_argument("--budget-scale", type=float, default=1.0, help="testing only")
    a = ap.parse_args()
    if a.part == "list":
        print(len(jobs()))
    elif a.part == "run":
        run(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
