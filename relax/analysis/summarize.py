#!/usr/bin/env python3
"""Summary tables for the experiments E0-E10 of the omegaps-relax study and their follow-ups
(E4T, E5B, E6B, E7B, E9B, E11, E13, E14, BOUNDS, STATS: see followups.py).

  python relax/analysis/summarize.py --results results                  # every experiment
  python relax/analysis/summarize.py --results results --exp E2,E3      # some of them
  python relax/analysis/summarize.py --results results --out reports/summary

Writes, in --out (default <results>/summary):
  progress.md / progress.csv   runs found against runs planned, per experiment and component
  E0.md ... E10.md             one file per experiment: its tables and headline counts
  summary.md                   progress + every selected experiment in one file
  *.csv                        the tables behind each section (e1_by_task_method.csv, e5_test_acc.csv, ...)

Each section degrades gracefully when its runs are missing or incomplete (it reports counts).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re

import numpy as np
import pandas as pd

DS = "audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo".split()
CIRC = [("cl", False), ("rl", False), ("pdt", False), ("cl", True), ("rl", True)]
OUT = []          # lines of the current section
OUTDIR = None     # set in main()


def md(s=""):
    OUT.append(s)


def circuit_tags():
    return [f"{ds}_{task}{'_soft' if soft else ''}" for ds in DS for task, soft in CIRC]


def jl(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return pd.DataFrame(rows)


def jfile(path):
    try:
        with open(path) as f:
            return json.loads(f.read().replace("-Infinity", "null").replace("Infinity", "null").replace("NaN", "null"))
    except Exception:
        return None


def table(df, floatfmt=".2f", index=False):
    if df is None or len(df) == 0:
        return "(no rows)"
    return df.to_markdown(index=index, floatfmt=floatfmt)


def save(df, name, R):
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(os.path.join(OUTDIR, name), index=False)


def nrows(pattern, need=None):
    """Number of JSON lines in the files matching pattern (with a non-null field `need`, if given)."""
    n = 0
    for f in glob.glob(pattern):
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                if need is None:
                    n += 1
                    continue
                try:
                    n += json.loads(line).get(need) is not None
                except json.JSONDecodeError:
                    pass
    return n


def nrows_where(pattern, key, value):
    """Number of JSON lines in the files matching pattern whose field `key` equals `value`."""
    df = jl(pattern)
    return int((df[key] == value).sum()) if key in df else 0


def nfiles(paths):
    return sum(os.path.exists(p) for p in paths)


def nfiles_ok(paths, key):
    """Files that exist and hold a non-null `key` (Gurobi JSONs: key 'obj'; skipped runs have none)."""
    n = 0
    for p in paths:
        j = jfile(p) if os.path.exists(p) else None
        n += bool(j) and j.get(key) is not None
    return n


# ============================================================================ progress
def progress(R):
    """Runs found against runs planned. Planned counts follow the sbatch arrays and hpc/make_grb_tasks.py."""
    md("## Progress — runs found against runs planned")
    j = lambda *a: os.path.join(R, *a)  # noqa: E731
    tags = circuit_tags()
    e7tags = [f"{ds}_k{k}_min{fr}" for ds in DS for k in (2, 3, 5) for fr in ("0.05", "0.1")] + \
             [f"{ds}_k{k}_min0.1_desc" for ds in DS for k in (2, 3, 5)]
    e8tags = [f"{ds}_k{k}" for ds in DS for k in (2, 5, 10)]
    e5m = "ripper corels brs greedyrl cart3 cart5 drnet rlnet5 rlnet10".split()
    e6m = "pdt2-grad pdt3-grad dl85-d2 dl85-d3 dl85-d4 dl85-d2-pairs cart2 cart3 cart4".split()
    rows = [
        ("E0", "evaluator cross-check (models)", nrows(j("e0", "crosscheck.jsonl")), 360),
        ("E1", "relaxation runs", nrows(j("e1", "*.jsonl"), "relaxed_obj"), 1950),
        ("E1", "two-phase hybrid runs", nrows(j("e1h", "*.jsonl"), "polished_loss"), 390),
        ("E2", "gradient runs (4 inits x 10 seeds)", nrows(j("e2g", "*.jsonl"), "polished_loss"), 2600),
        ("E2", "HiGHS cold 1 h", nfiles([j("e2", f"{t}.json") for t in tags]), 65),
        ("E2", "Gurobi cold 20 min", nfiles_ok([j("e2_grb", f"{t}.json") for t in tags], "obj"), 65),
        ("E3", "HiGHS warm 1 h", nfiles([j("e3", t, "warm.json") for t in tags]), 65),
        ("E3", "HiGHS local branching (lb1, lb2)", nfiles([j("e3", t, "lb2.json") for t in tags]), 65),
        ("E3", "Gurobi warm 10 min", nfiles_ok([j("e3_grb", t, "warm.json") for t in tags], "obj"), 65),
        ("E4", "planted m-of-n runs", nrows(j("e4", "*.jsonl")), 2700),
    ]
    for m in e5m:
        rows.append(("E5", f"baseline {m} (folds)", nrows(j("e5", f"*_{m}.jsonl"), "test_acc"), 130))
    rows += [
        ("E5", "gradient alpha-gate CV runs", nrows(j("e5s", "*.jsonl"), "test_loss_final"), 1300),
        ("E5/E6", "omegaps greedy + HiGHS CV", nfiles([f for f in glob.glob(j("e56_exact", "*.json")) if not f.endswith("_alpha0.json")]), 130),
    ]
    for m in e6m:
        rows.append(("E6", f"{m} (folds)", nrows(j("e6", f"*_{m}.jsonl"), "test_acc"), 130))
    rows += [
        ("E7", "gradient settings", nfiles([j("e7", f"{t}_grad.jsonl") for t in e7tags]), 117),
        ("E7", "Gurobi 15 min", nfiles_ok([j("e7", f"{t}_grb.json") for t in e7tags], "obj"), 117),
        ("E8", "gradient + ASSO", nfiles([j("e8", f"{t}_grad.jsonl") for t in e8tags]), 39),
        ("E8", "omegaps greedy", nfiles([j("e8", f"{t}_greedy.json") for t in e8tags]), 39),
        ("E8", "Gurobi warm 15 min", nfiles_ok([j("e8", f"{t}_grbwarm.json") for t in e8tags], "obj"), 39),
        ("E9", "settings (gradient + greedy)", nfiles(glob.glob(j("e9", "*.jsonl"))), 108),
        ("E9", "HiGHS (N <= 100k)", nrows_where(j("e9", "*.jsonl"), "method", "omegaps-highs"), 96),
        ("E10", "runs (13 x 2 tasks x 2 methods x 10 folds x 10 seeds)", nrows(j("e10", "*.jsonl"), "test_loss_final"), 5200),
    ]
    df = pd.DataFrame(rows, columns=["experiment", "component", "found", "planned"])
    df["status"] = np.where(df.found >= df.planned, "complete", np.where(df.found == 0, "missing", "partial"))
    save(df, "progress.csv", R)
    md("Planned counts follow the sbatch arrays and the Gurobi queue (hpc/make_grb_tasks.py). "
       "E8 HiGHS runs only on small matrices (n*d*k <= 3e6); E8 Gurobi skips larger ones. E8 omegaps greedy "
       "is stopped after 4000 s: on mush and spli with k = 5, 10 it overruns its own 1 h limit and leaves no model. "
       "E9 HiGHS at N = 100k gives no result within 8 h despite its 600 s limit (6 settings).")
    md(table(df, floatfmt=".0f"))


def circuit_name(task, soft):
    return f"{task}{'-soft' if soft else ''}"


# ============================================================================ E0
def e0(R):
    md("## E0 — exactness and evaluator agreement")
    for f in ("exactness.txt", "crosscheck.txt"):
        p = os.path.join(R, "e0", f)
        if os.path.exists(p):
            md("```\n" + open(p).read().strip() + "\n```")
    df = jl(os.path.join(R, "e0", "crosscheck.jsonl"))
    if len(df):
        g = df.groupby(["task", "soft"]).agg(models=("match", "size"), match=("match", "sum")).reset_index()
        md(table(g))
        save(df, "e0_crosscheck.csv", R)


# ============================================================================ E1
def e1(R):
    md("## E1 — rounding gap of each relaxation")
    df = jl(os.path.join(R, "e1", "*.jsonl"))
    if not len(df):
        md("(no runs)")
        return
    err = df[df.get("error").notna()] if "error" in df else df.iloc[0:0]
    df = df[df["relaxed_obj"].notna()].copy() if "relaxed_obj" in df else df
    md(f"{len(df)} runs ({len(err)} failed); seeds: {sorted(df.seed.unique().tolist())}")
    df["lost"] = df["native_round_loss"] > df["relaxed_obj"] + 1e-9
    df["loss_pts"] = 100 * (df["native_round_loss"] - df["relaxed_obj"])
    g = df.groupby(["task", "method"]).agg(
        runs=("lost", "size"), relaxed=("relaxed_obj", "mean"), own_round=("native_round_loss", "mean"),
        lost_runs=("lost", "sum"), max_loss_pts=("loss_pts", "max"), t1_round=("t1_round_loss", "mean"),
        polished=("polished_loss", "mean")).reset_index()
    for c in ("relaxed", "own_round", "t1_round", "polished"):
        g[c] = 100 * g[c]
    md("Mean % training error over runs (k = 5, depth-2 trees, 1000 epochs, prototype init).")
    md(table(g))
    save(g, "e1_by_task_method.csv", R)
    # T1 monotonicity: t1 loss <= exact F at theta (always, theorem) -- check
    viol = (df["t1_round_loss"] > df["exact_F_at_theta"] + 1e-9).sum()
    md(f"T1 rounding above F(theta) in {viol} of {len(df)} runs (theorem: 0).")
    # best polished per instance (best over seeds, ties count for every method)
    best = df.groupby(["dataset", "task", "method"])["polished_loss"].min().reset_index()
    top = best.groupby(["dataset", "task"])["polished_loss"].transform("min")
    best["is_best"] = best["polished_loss"] <= top + 1e-12
    wins = best.groupby("method")["is_best"].sum().reset_index().rename(columns={"is_best": "best_or_tied"})
    md(f"Instances where a method reaches the best polished error (of {best.groupby(['dataset','task']).ngroups}):")
    md(table(wins))
    save(best, "e1_best_polished.csv", R)
    h = jl(os.path.join(R, "e1h", "*.jsonl"))
    if len(h) and "polished_loss" in h:
        ex = df[df.method == "exact"]
        m = h.merge(ex[["dataset", "task", "seed", "polished_loss"]], on=["dataset", "task", "seed"],
                    suffixes=("_hybrid", "_exact"))
        gh = m.groupby("task").agg(runs=("seed", "size"), hybrid=("polished_loss_hybrid", "mean"),
                                   exact=("polished_loss_exact", "mean")).reset_index()
        gh[["hybrid", "exact"]] *= 100
        inst = m.groupby(["dataset", "task"])[["polished_loss_hybrid", "polished_loss_exact"]].mean()
        better = int((inst.polished_loss_hybrid < inst.polished_loss_exact - 1e-12).sum())
        worse = int((inst.polished_loss_hybrid > inst.polished_loss_exact + 1e-12).sum())
        md(f"Two-phase hybrid vs exact (polished %, same seeds): better on {better}, worse on {worse} of {len(inst)} instances.")
        md(table(gh))
        save(m, "e1_hybrid_vs_exact.csv", R)


# ============================================================================ E2
def e2(R):
    md("## E2 — gradient + polish vs MIP optimum (training errors, full data)")
    g = jl(os.path.join(R, "e2g", "*.jsonl"))
    rows = []
    for ds in DS:
        for task, soft in CIRC:
            tag = f"{ds}_{task}{'_soft' if soft else ''}"
            r = dict(dataset=ds, circuit=circuit_name(task, soft))
            if len(g):
                sub = g[(g.dataset == ds) & (g.task == task) & (g.soft.fillna(False) == soft)]
                if "polished_loss" in sub and len(sub):
                    n = sub.n_examples.iloc[0]
                    errs = (sub.polished_loss * n).round()
                    u = errs[sub.init == "uniform"]
                    p = errs[sub.init == "prototype"]
                    r.update(grad_runs=len(sub), uniform_best=u.min() if len(u) else None,
                             uniform_median=u.median() if len(u) else None,
                             proto_best=p.min() if len(p) else None, proto_median=p.median() if len(p) else None,
                             grad_best=errs.min(), grad_median_s=sub.fit_s.median())
            h = jfile(os.path.join(R, "e2", f"{tag}.json"))
            if h:
                r.update(highs=h["error"], highs_opt=h["proved_optimal"], highs_gap=h["mip_gap"],
                         highs_s=h["runtime_ms"] / 1000)
            q = jfile(os.path.join(R, "e2_grb", f"{tag}.json"))
            if q and q.get("obj") is not None:
                r.update(gurobi=q["obj"], gurobi_bound=q.get("bound"), gurobi_opt=q.get("proved_optimal"),
                         gurobi_s=q.get("runtime"))
            rows.append(r)
    df = pd.DataFrame(rows)
    save(df, "e2_gradient_vs_mip.csv", R)
    md("Errors (counts). grad: exact relaxation + T1 + polish, 10 seeds per init; uniform = U(0, 0.15), "
       "prototype pools item scales 0.1/0.3/0.5. HiGHS: omegaps cold MIP 1 h, 4 threads. "
       "Gurobi: cold, 20 min, 16 threads (bound = proven lower bound).")
    md(table(df, floatfmt=".1f"))
    if "grad_best" in df and "highs" in df:
        d = df.dropna(subset=["grad_best"])
        ref = d[["highs", "gurobi"]].min(axis=1) if "gurobi" in d else d["highs"]
        ok = d[ref.notna()]
        refo = ref[ref.notna()]
        md(f"Gradient best matches or beats the best MIP incumbent on {(ok.grad_best <= refo).sum()} of {len(ok)} circuits; "
           f"strictly better on {(ok.grad_best < refo).sum()}.")
        if "gurobi_bound" in d:
            b = d.dropna(subset=["gurobi_bound"])
            md(f"Gradient best proven optimal (equals Gurobi bound) on {(b.grad_best <= np.ceil(b.gurobi_bound - 1e-6)).sum()} of {len(b)}.")


# ============================================================================ E3
def _highs_pd_integral(log):
    try:
        txt = open(log).read()
    except Exception:
        return None
    m = re.findall(r"P-D integral\s+([0-9.eE+-]+)", txt)
    return float(m[-1]) if m else None


def _primal_integral(traj, opt, T):
    """Primal integral of a Gurobi trajectory [(t, incumbent, bound)], gap to opt normalised."""
    if not traj or opt is None:
        return None
    pts = sorted((t, inc) for t, inc, _ in traj if inc is not None and inc < 1e99)
    if not pts:
        return None
    area, last_t, last_g = 0.0, 0.0, 1.0
    for t, inc in pts:
        area += last_g * (min(t, T) - last_t)
        last_t = min(t, T)
        last_g = 0.0 if inc <= opt + 1e-9 else (inc - opt) / max(abs(inc), abs(opt), 1e-9)
    area += last_g * (T - last_t)
    return area


def e3(R):
    md("## E3 — does a gradient warm start help the MIP?")
    rows = []
    for i in range(65):
        ds = DS[i // 5]
        task, soft = CIRC[i % 5]
        tag = f"{ds}_{task}{'_soft' if soft else ''}"
        r = dict(dataset=ds, circuit=circuit_name(task, soft))
        d = os.path.join(R, "e3", tag)
        ev = jfile(os.path.join(d, "eval.json"))
        if ev:
            r["grad_model"] = ev["error"]
        cold = jfile(os.path.join(R, "e2", f"{tag}.json"))
        if cold:
            r.update(cold=cold["error"], cold_opt=cold["proved_optimal"], cold_pd=_highs_pd_integral(os.path.join(R, "e2", f"{tag}.highs.log")))
        for name in ("warm", "lb2"):
            w = jfile(os.path.join(d, f"{name}.json"))
            if w:
                r.update({name: w["error"], f"{name}_opt": w["proved_optimal"],
                          f"{name}_pd": _highs_pd_integral(os.path.join(d, f"{name}.highs.log"))})
        lb1 = jfile(os.path.join(d, "lb1.json"))
        if lb1:
            r["lb1"] = lb1["error"]
        gc = jfile(os.path.join(R, "e2_grb", f"{tag}.json"))
        gw = jfile(os.path.join(R, "e3_grb", tag, "warm.json"))
        if gc and gc.get("obj") is not None:
            r.update(grb_cold=gc["obj"], grb_cold_bound=gc.get("bound"))
        if gw and gw.get("obj") is not None:
            r.update(grb_warm=gw["obj"], grb_warm_bound=gw.get("bound"))
        if gc and gw and gc.get("obj") is not None and gw.get("obj") is not None:
            # common horizon: the warm run's limit; the cold incumbent is read off its trajectory
            T = min(gc.get("time_limit", 1200), gw.get("time_limit", 1200))
            cold_T = [inc for t, inc, _ in (gc.get("trajectory") or []) if t <= T and inc is not None and inc < 1e99]
            r["grb_cold_at_T"] = min(cold_T) if cold_T else None
            best = min([gw["obj"]] + ([r["grb_cold_at_T"]] if r["grb_cold_at_T"] is not None else []))
            r["grb_cold_pi"] = _primal_integral(gc.get("trajectory"), best, T)
            r["grb_warm_pi"] = _primal_integral(gw.get("trajectory"), best, T)
        rows.append(r)
    df = pd.DataFrame(rows)
    save(df, "e3_warm_start.csv", R)
    md("HiGHS (omegaps): cold = E2 (1 h); warm = gradient model as start (1 h); lb1 = local branching radius 20 "
       "(10 min); lb2 = warm from lb1 (50 min). pd = HiGHS primal-dual integral (lower is better). "
       "Gurobi: cold (E2, 20 min) vs warm (10 min); pi = primal integral over the first 10 min w.r.t. the better of the two.")
    md(table(df, floatfmt=".1f"))
    if "warm" in df and "cold" in df:
        d = df.dropna(subset=["warm", "cold"])
        md(f"HiGHS final error: warm < cold on {(d.warm < d.cold).sum()}, equal {(d.warm == d.cold).sum()}, "
           f"worse {(d.warm > d.cold).sum()} (of {len(d)}). Proved optimal: cold {int(d.cold_opt.sum())}, warm {int(d.warm_opt.sum())}.")
        dd = d.dropna(subset=["warm_pd", "cold_pd"])
        if len(dd):
            md(f"HiGHS P-D integral lower with warm start on {(dd.warm_pd < dd.cold_pd).sum()} of {len(dd)}; "
               f"median ratio warm/cold {np.median(dd.warm_pd / dd.cold_pd.replace(0, np.nan)):.2f}.")
    if "lb2" in df and "warm" in df:
        d = df.dropna(subset=["lb2", "warm"])
        md(f"Local branching then warm (lb2) vs warm: better {(d.lb2 < d.warm).sum()}, equal {(d.lb2 == d.warm).sum()}, worse {(d.lb2 > d.warm).sum()}.")
    if "grb_warm" in df and "grb_cold" in df:
        d = df.dropna(subset=["grb_warm", "grb_cold"])
        md(f"Gurobi warm (10 min) vs cold after 20 min: better {(d.grb_warm < d.grb_cold).sum()}, equal {(d.grb_warm == d.grb_cold).sum()}, worse {(d.grb_warm > d.grb_cold).sum()} (of {len(d)}).")
        if "grb_cold_at_T" in d:
            e = d.dropna(subset=["grb_cold_at_T"])
            md(f"At the same 10 min horizon: warm better {(e.grb_warm < e.grb_cold_at_T).sum()}, equal {(e.grb_warm == e.grb_cold_at_T).sum()}, worse {(e.grb_warm > e.grb_cold_at_T).sum()} (of {len(e)}; cold runs without an incumbent by 10 min: {len(d) - len(e)}).")
        dd = d.dropna(subset=["grb_warm_pi", "grb_cold_pi"])
        if len(dd):
            md(f"Gurobi primal integral lower with warm start on {(dd.grb_warm_pi < dd.grb_cold_pi).sum()} of {len(dd)}.")


# ============================================================================ E4
def e4(R):
    md("## E4 — planted m-of-n concepts: alpha-gates vs DNFs")
    p = jl(os.path.join(R, "e4_pilot", "*.jsonl"))
    if len(p):
        g = p.groupby("variant").agg(runs=("recovered", "size"), recovered=("recovered", "mean"),
                                     train_error=("train_error", "mean"), secs=("secs", "mean")).reset_index()
        md("Pilot (initialisation study, 3 restarts each):")
        md(table(g.sort_values("recovered", ascending=False), floatfmt=".3f"))
        save(p, "e4_pilot.csv", R)
    df = jl(os.path.join(R, "e4", "*.jsonl"))
    if not len(df):
        md("(no runs)")
        return
    save(df, "e4_planted.csv", R)
    a = df[df.learner == "alpha-k1"]
    g = a.groupby(["n", "noise"]).agg(configs=("m", "nunique"), runs=("recovered", "size"),
                                      recovered=("recovered", "mean"), test_error=("test_error", "mean"),
                                      secs=("secs", "mean")).reset_index()
    md("alpha-gate (k = 1, 15 restarts over the init portfolio) recovery rate of the exact planted (J, m):")
    md(table(g, floatfmt=".3f"))
    piv = df.groupby(["n", "m", "noise", "learner"]).test_error.mean().unstack("learner").reset_index()
    save(piv, "e4_test_error_by_config.csv", R)
    # where does alpha beat the best DNF
    dnf_cols = [c for c in piv.columns if str(c).startswith("dnf-")]
    piv["best_dnf"] = piv[dnf_cols].min(axis=1)
    piv["alpha_minus_best_dnf"] = piv["alpha-k1"] - piv["best_dnf"]
    md("Mean test error, alpha-gate minus best DNF (k in 1,2,5,10,20), negative = alpha better; by n and m/n band:")
    piv["m_over_n"] = pd.cut(piv.m / piv.n, [0, 0.25, 0.5, 0.75, 0.99, 1.0], labels=["<=.25", ".25-.5", ".5-.75", ".75-<1", "=1 (AND)"])
    md(table(piv.groupby(["noise", "m_over_n"], observed=True)[["alpha-k1", "best_dnf", "alpha_minus_best_dnf"]].mean().reset_index(), floatfmt=".4f"))
    rec = a.groupby(["n", "m"]).recovered.mean().unstack("m")
    md("Recovery rate by (n, m), all noise levels:")
    md(table(rec.reset_index(), floatfmt=".2f"))


# ============================================================================ E5
_FOLD_N = {}


def fold_sizes(ds, k):
    """Exact test-fold sizes of the omegaps CV (audit A6: dividing by round(N / k) was wrong on
    datasets whose N is not a multiple of k)."""
    if (ds, k) not in _FOLD_N:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        from omegaps_relax import data as D
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "cp4im", ds + ".dat")
        _, y = D.load_dat(root)
        _FOLD_N[(ds, k)] = [len(f) for f in D.stratified_folds(y, k, D.CV_SEED)]
    return _FOLD_N[(ds, k)]


def e5(R):
    md("## E5 — rule sets and rule lists against baselines (10-fold CV, omegaps split)")
    b = jl(os.path.join(R, "e5", "*.jsonl"))
    parts = []
    if len(b):
        ok = b[b.get("test_acc").notna()] if "test_acc" in b else b.iloc[0:0]
        parts.append(ok[["dataset", "method", "fold", "train_acc", "test_acc", "n_rules", "n_literals", "fit_s"]])
        fails = b[b.get("error").notna()] if "error" in b else b.iloc[0:0]
        if len(fails):
            md("Baseline failures/timeouts: " + ", ".join(f"{k}: {v}" for k, v in fails.groupby("method").size().items()))
    # our gradient: E10 (itemsets) and e5s (alpha-gates), best of seeds by training error per fold
    for name, pat in (("e10", "e10"), ("e5s", "e5s"), ("e10h", "e10h")):
        g = jl(os.path.join(R, pat, "*.jsonl"))
        if not len(g) or "test_loss_final" not in g:
            continue
        g = g[g.test_loss_final.notna()]
        g["soft"] = g.get("soft", False)
        g["soft"] = g["soft"].fillna(False)
        for (task, method, soft), sub in g.groupby(["task", "method", "soft"]):
            sel = sub.loc[sub.groupby(["dataset", "fold"]).polished_loss.idxmin()]
            parts.append(pd.DataFrame(dict(dataset=sel.dataset, method=f"grad-{method}-{circuit_name(task, soft)}",
                                           fold=sel.fold, train_acc=1 - sel.polished_loss,
                                           test_acc=1 - sel.test_loss_final, fit_s=sel.fit_s)))
    # exact solvers (omegaps CV)
    for f in glob.glob(os.path.join(R, "e56_exact", "*.json")):
        r = jfile(f)
        if not r or not r.get("cv"):
            continue
        tag = os.path.basename(f)[:-5]
        ds, rest = tag.split("_", 1)
        cv = r["cv"]
        n = r["n_transactions"]
        # *_alpha0.json: soft greedy before the fix (all thresholds started at alpha = 0)
        old = "-alpha0" if tag.endswith("_alpha0") else ""
        parts.append(pd.DataFrame(dict(dataset=ds, method=f"omegaps-{r['solver']}{old}-{circuit_name(r['problem'], r['soft'])}",
                                       fold=list(range(cv["folds"])), train_acc=cv["mean_train_accuracy"],
                                       test_acc=[1 - e / nf for e, nf in zip(cv["fold_test_errors"], fold_sizes(ds, cv["folds"]))],
                                       fit_s=cv["mean_time_ms"] / 1000)))  # train_acc, fit_s: CV means, not per fold
    if not parts:
        md("(no runs)")
        return
    df = pd.concat(parts, ignore_index=True)
    save(df, "e5_cv_folds.csv", R)
    acc = df.groupby(["dataset", "method"]).test_acc.mean().unstack("method")
    md("Mean test accuracy over 10 folds (omegaps rows: fold test errors / exact fold size):")
    md(table((100 * acc).reset_index(), floatfmt=".1f"))
    save((100 * acc).reset_index(), "e5_test_acc.csv", R)
    rank = acc.rank(axis=1, ascending=False).mean().sort_values()
    md("Average rank over datasets (1 = best):")
    md(table(rank.reset_index().rename(columns={0: "avg_rank"}), floatfmt=".2f"))
    if "n_rules" in df:
        sz = df.dropna(subset=["n_rules"]).groupby("method")[["n_rules", "n_literals", "fit_s"]].mean().reset_index()
        md("Model size and fit time of the baselines (means over datasets and folds):")
        md(table(sz, floatfmt=".1f"))


# ============================================================================ E6
def e6(R):
    md("## E6 — itemset trees vs DL8.5 and CART (10-fold CV)")
    df = jl(os.path.join(R, "e6", "*.jsonl"))
    parts = []
    if len(df) and "test_acc" in df:
        parts.append(df[df.test_acc.notna()][["dataset", "method", "fold", "train_acc", "test_acc", "n_internal", "n_literals", "fit_s"]])
        if "error" in df and df.error.notna().any():
            md("Failures: " + ", ".join(f"{k}: {v}" for k, v in df[df.error.notna()].groupby("method").size().items()))
    for f in glob.glob(os.path.join(R, "e56_exact", "*_pdt_*.json")):
        r = jfile(f)
        if r and r.get("cv"):
            cv, n = r["cv"], r["n_transactions"]
            parts.append(pd.DataFrame(dict(dataset=r["dataset"], method=f"pdt2-{r['solver']}", fold=list(range(cv["folds"])),
                                           train_acc=cv["mean_train_accuracy"],
                                           test_acc=[1 - e / nf for e, nf in zip(cv["fold_test_errors"], fold_sizes(r["dataset"], cv["folds"]))],
                                           fit_s=cv["mean_time_ms"] / 1000)))
    if not parts:
        md("(no runs)")
        return
    df = pd.concat(parts, ignore_index=True)
    save(df, "e6_cv_folds.csv", R)
    for what in ("train_acc", "test_acc"):
        t = df.groupby(["dataset", "method"])[what].mean().unstack("method")
        md(f"Mean {what.replace('_', ' ')} (%):")
        md(table((100 * t).reset_index(), floatfmt=".1f"))
        save((100 * t).reset_index(), f"e6_{what}.csv", R)
    sz = df.groupby("method")[["n_internal", "n_literals", "fit_s"]].mean().reset_index()
    md("Size (internal nodes, items in node tests) and fit time:")
    md(table(sz, floatfmt=".1f"))


# ============================================================================ E7
def e7(R):
    md("## E7 — exactly-one clustering with a minimum cluster size")
    g = jl(os.path.join(R, "e7", "*_grad.jsonl"))
    rows = []
    for f in sorted(glob.glob(os.path.join(R, "e7", "*_grb.json"))):
        r = jfile(f)
        if r:
            rows.append(dict(dataset=r["dataset"], k=r["k"], min_frac=r["min_frac"], objective="desc" if r.get("lam") else "cp2019",
                             grb_errors=r.get("errors"), grb_obj=r.get("obj"), grb_bound=r.get("bound"),
                             grb_opt=r.get("proved_optimal"), grb_items=sum(r.get("n_items") or []) if r.get("n_items") else None))
    G = pd.DataFrame(rows)
    if len(g):
        g["objective"] = g.get("objective", "cp2019")
        g["objective"] = g["objective"].fillna("cp2019")
        un = g[g.method == "exact-unconstrained"]
        un = un[un.objective == "cp2019"]
        z0 = un[un.errors == 0]
        md(f"Unconstrained CP 2019 objective (gradient): {len(z0)} of {len(un)} runs reach 0 errors; "
           f"{int((~z0.feasible.astype(bool)).sum())} of those violate the minimum size (degenerate clusters).")
        la = g[g.method == "exact-lagrangian"].copy()
        la["n_items_tot"] = la.n_items.apply(lambda v: sum(v) if isinstance(v, list) else None)
        best = la.sort_values(["feasible", "errors", "n_items_tot"], ascending=[False, True, False]) \
            .groupby(["dataset", "k", "min_frac", "objective"]).head(1)
        best = best[["dataset", "k", "min_frac", "objective", "errors", "feasible", "n_items_tot", "purity", "nmi", "secs"]]
        best = best.rename(columns={"errors": "grad_errors", "n_items_tot": "grad_items"})
        if len(G):
            best = best.merge(G, on=["dataset", "k", "min_frac", "objective"], how="outer")
        save(best, "e7_clustering.csv", R)
        md("Best of 5 seeds (feasible first, then errors, then description length) vs Gurobi (15 min, 16 threads):")
        md(table(best.sort_values(["objective", "dataset", "k", "min_frac"]), floatfmt=".2f"))
        for obj in ("cp2019", "desc"):
            z = best[best.objective == obj]
            if not len(z) or "grb_errors" not in z:
                continue
            both = z[z.grad_errors.notna() & z.grb_errors.notna()]
            feas = both[both.feasible.astype(bool)]
            md(f"Objective {obj}, min size: {len(z)} settings. Gradient feasible on {int(z.feasible.astype(bool).sum())} "
               f"(feasible with 0 errors: {int((z.feasible.astype(bool) & (z.grad_errors == 0)).sum())}). "
               f"Gurobi proves optimality on {int(z.grb_opt.fillna(0).astype(bool).sum())} and reaches 0 errors on "
               f"{int((z.grb_errors == 0).sum())} of {int(z.grb_errors.notna().sum())} with an error count "
               f"(one-hot attributes give exact partitions). Feasible gradient solutions against Gurobi's errors: "
               f"better {int((feas.grad_errors < feas.grb_errors).sum())}, equal {int((feas.grad_errors == feas.grb_errors).sum())}, "
               f"worse {int((feas.grad_errors > feas.grb_errors).sum())} (of {len(feas)}; {len(both) - len(feas)} gradient "
               f"solutions infeasible).")


# ============================================================================ E8
def e8(R):
    md("## E8 — Boolean matrix factorisation (reconstruction errors, cells)")
    g = jl(os.path.join(R, "e8", "*_grad.jsonl"))
    rows = []
    for ds in DS:
        for k in (2, 5, 10):
            r = dict(dataset=ds, k=k)
            if len(g):
                s = g[(g.dataset == ds) & (g.k == k)]
                if len(s):
                    r["cells"] = int(s.cells.iloc[0])
                    ex = s[s.method == "exact"]
                    r.update(grad_best=ex.error.min() if len(ex) else None, grad_median=ex.error.median() if len(ex) else None,
                             grad_s=ex.secs.median() if len(ex) else None)
                    for mth in ("asso", "asso+polish"):
                        x = s[s.method == mth]
                        if len(x):
                            r[mth] = x.error.iloc[0]
            for name, key in (("greedy", "greedy"), ("highs", "highs")):
                j = jfile(os.path.join(R, "e8", f"{ds}_k{k}_{name}.json"))
                if j:
                    r[key] = j["error"]
                    if name == "highs":
                        r["highs_opt"] = j["proved_optimal"]
            j = jfile(os.path.join(R, "e8", f"{ds}_k{k}_grbwarm.json"))
            if j and j.get("obj") is not None:
                r.update(grb_warm=j["obj"], grb_bound=j.get("bound"))
            rows.append(r)
    df = pd.DataFrame(rows)
    save(df, "e8_bmf.csv", R)
    md("grad: exact relaxation, block T1 rounding + block polish (best / median of 5 seeds). ASSO best tau. "
       "omegaps greedy (1 h), HiGHS (1 h, small matrices), Gurobi warm-started from the best of grad/ASSO+polish (15 min).")
    md(table(df, floatfmt=".0f"))
    if "grad_best" in df:
        d = df.dropna(subset=["grad_best"])
        for c in ("asso", "asso+polish", "greedy", "highs"):
            if c in d:
                dd = d.dropna(subset=[c])
                md(f"grad best vs {c}: better {(dd.grad_best < dd[c]).sum()}, equal {(dd.grad_best == dd[c]).sum()}, worse {(dd.grad_best > dd[c]).sum()} (of {len(dd)}).")


# ============================================================================ E9
def e9(R):
    md("## E9 — scaling")
    df = jl(os.path.join(R, "e9", "*.jsonl"))
    if not len(df):
        md("(no runs)")
        return
    save(df, "e9_scaling.csv", R)
    for axis, col in (("N", "N"), ("m", "m"), ("k", "k")):
        s = df[df.axis == axis]
        if not len(s):
            continue
        t = s.groupby([col, "task", "method"]).agg(error=("error", "mean"), secs=("secs", "mean")).reset_index()
        tt = t.pivot_table(index=[col, "task"], columns="method", values=["secs", "error"]).reset_index()
        tt.columns = [" ".join(map(str, c)).strip() for c in tt.columns]
        pe = s.groupby([col, "task"]).planted_error.mean().reset_index()
        tt = tt.merge(pe, on=[col, "task"])
        md(f"Axis {axis} (means over 3 seeds; seconds and training errors; planted_error = error of the planted model):")
        md(table(tt, floatfmt=".1f"))
    gr = df[df.method == "grad-exact"]
    if "s_per_epoch" in gr:
        x = gr[gr.axis == "N"].groupby("N").s_per_epoch.mean()
        if len(x) > 1:
            slope = np.polyfit(np.log(x.index.values.astype(float)), np.log(x.values), 1)[0]
            md(f"Gradient time per epoch grows as N^{slope:.2f} along the N axis.")


# ============================================================================ E10
def e10(R):
    md("## E10 — stability over seeds and CV folds")
    df = jl(os.path.join(R, "e10", "*.jsonl"))
    if not len(df) or "test_loss_final" not in df:
        md("(no runs)")
        return
    df = df[df.test_loss_final.notna()]
    md(f"{len(df)} runs.")
    df["test_acc"] = 1 - df.test_loss_final
    df["train_acc"] = 1 - df.polished_loss
    per_fold = df.groupby(["dataset", "task", "method", "fold"]).agg(seed_sd=("test_acc", "std"), mean=("test_acc", "mean"))
    g = df.groupby(["dataset", "task", "method"]).agg(test_acc=("test_acc", "mean"), train_acc=("train_acc", "mean")).reset_index()
    sd = per_fold.groupby(["dataset", "task", "method"]).seed_sd.mean().reset_index()
    fold_sd = per_fold.groupby(["dataset", "task", "method"])["mean"].std().reset_index().rename(columns={"mean": "fold_sd"})
    g = g.merge(sd, on=["dataset", "task", "method"]).merge(fold_sd, on=["dataset", "task", "method"])
    for c in ("test_acc", "train_acc", "seed_sd", "fold_sd"):
        g[c] *= 100
    save(g, "e10_stability.csv", R)
    md("Test / train accuracy (%), seed_sd = mean over folds of the std over 10 seeds, fold_sd = std over folds of the seed-mean:")
    md(table(g, floatfmt=".2f"))
    a = g.groupby(["task", "method"])[["test_acc", "train_acc", "seed_sd", "fold_sd"]].mean().reset_index()
    md("Averages over datasets:")
    md(table(a, floatfmt=".2f"))


SECTIONS = {"progress": progress, "E0": e0, "E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6,
            "E7": e7, "E8": e8, "E9": e9, "E10": e10}


def _add_followups():
    """Follow-up sections (followups.py); STATS last, as it reads the E5 tables written above."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.modules.setdefault("summarize", sys.modules[__name__])
    import followups
    SECTIONS.update(followups.SECTIONS)


def main():
    global OUTDIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="results root (default: results)")
    ap.add_argument("--out", default=None, help="output folder (default: <results>/summary)")
    ap.add_argument("--exp", default="all", help="comma-separated subset, e.g. E1,E5 (default: all)")
    a = ap.parse_args()
    _add_followups()
    R = a.results
    OUTDIR = a.out or os.path.join(R, "summary")
    os.makedirs(OUTDIR, exist_ok=True)
    want = list(SECTIONS) if a.exp == "all" else ["progress"] + [e.strip().upper() for e in a.exp.split(",")]
    unknown = [e for e in want if e not in SECTIONS]
    if unknown:
        ap.error(f"unknown experiment(s) {unknown}; choose from {list(SECTIONS)[1:]}")
    allout = ["# omegaps-relax experiments: results summary"]
    for name in want:
        OUT.clear()
        try:
            SECTIONS[name](R)
        except Exception as ex:  # keep going: partial results are still useful
            import traceback
            md(f"(section failed: {ex!r})\n```\n{traceback.format_exc()[-1500:]}\n```")
        text = "\n\n".join(OUT) + "\n"
        with open(os.path.join(OUTDIR, f"{name}.md"), "w") as f:
            f.write(text)
        allout.append(text)
    with open(os.path.join(OUTDIR, "summary.md"), "w") as f:
        f.write("\n\n".join(allout))
    print(f"wrote {len(want)} sections to {OUTDIR} (summary.md, {', '.join(n + '.md' for n in want)})")


if __name__ == "__main__":
    main()
