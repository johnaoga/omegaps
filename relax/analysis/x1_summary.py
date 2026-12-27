#!/usr/bin/env python3
"""X1 summary: gradient vs local search at scale (results/x1/jobs/*.json).

Per configuration (data, task, k) and method, medians over the 10 seeds of:
  err@B    training error (% of rows) at the job's budget B, CPU-equal: for grad_full the best of
           its rounded curve and of its LS trace up to B (its gradient time counts);
  final    error at the end of the job (grad_full: gradient + descent + B more seconds of ILS);
  test     test error (%) of the final model (real data);
  t*       seconds to reach the planted error (planted data; inf if never).
Then paired tests over configurations (median over seeds): rand_ls against each other method
(Wilcoxon signed-rank on err@B, wins/ties/losses). Curves: median error over seeds on a log
time grid, x1_curves.csv and x1_curves.png.

  python relax/analysis/x1_summary.py --results results/x1 --out reports/summary
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METHODS = ["grad_full", "grad_mb", "rand_ls", "sub2k", "greedy"]
GRID = np.unique(np.round(np.logspace(-1, np.log10(3600), 40), 2))


def traj(d):
    """[(seconds, training errors)] of a job, gradient curve included, time from the job start."""
    m = d["method"]
    pts = []
    if m in ("grad_full", "grad_mb"):
        pts += [(s, e) for s, e in (d.get("curve") or []) if e is not None]
        pts.append((d["train_s"], d["round_err"]))
        pts.append((d["flip_s"], d["flip_err"]))
        pts += [tuple(p) for p in d.get("ls_trace", [])]
    elif m == "rand_ls":
        pts += [tuple(p) for p in d.get("ls_trace", [])]
    elif m == "sub2k":
        pts.append((d["sub_s"], d["full_err"]))
        pts.append((d["total_s"], d["polish_err"]))
    elif m == "greedy":
        pts.append((d["greedy_s"], d["greedy_err"]))
    pts.sort()
    return pts


def best_at(pts, t, tol=0.01):
    """Best error found by time t (1 % slack: a step that ends a hair past t still counts)."""
    v = [e for s, e in pts if s <= t * (1 + tol)]
    return min(v) if v else np.nan


def t_reach(pts, target):
    for s, e in pts:
        if e <= target:
            return s
    return np.inf


def final_err(d):
    return {"grad_full": d.get("ls_err"), "grad_mb": d.get("ls_err"), "rand_ls": d.get("ls_err"),
            "sub2k": d.get("polish_err"), "greedy": d.get("greedy_err")}[d["method"]]


def final_test(d):
    return {"grad_full": d.get("ls_test"), "grad_mb": d.get("ls_test"), "rand_ls": d.get("ls_test"),
            "sub2k": d.get("polish_test"), "greedy": d.get("greedy_test")}[d["method"]]


def table(df, fmt=".3f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{r[c]:{fmt}}" if isinstance(r[c], (float, np.floating)) else str(r[c])
                                     for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/x1")
    ap.add_argument("--out", default="reports/summary")
    a = ap.parse_args()
    rows, curves, errors = [], [], []
    for f in glob.glob(os.path.join(a.results, "jobs", "*.json")):
        d = json.load(open(f))
        if "error" in d and "method" in d and final_err(d) is None:
            errors.append(d)
            continue
        pts = traj(d)
        n = d["n"]
        B = d["budget"]
        r = dict(family=d["family"], data=d["data"], task=d["task"], k=d["k"], seed=d["seed"], method=d["method"],
                 n=n, B=B, err_B=100 * best_at(pts, B) / n, final=100 * final_err(d) / n,
                 secs=pts[-1][0] if pts else np.nan, train_s=d.get("train_s", np.nan),
                 epochs=d.get("epochs_run", np.nan))
        if d.get("planted_error") is not None:
            r["planted"] = 100 * d["planted_error"] / n
            r["t_star"] = t_reach(pts, d["planted_error"])
        if final_test(d) is not None and d.get("n_test"):
            r["test"] = 100 * final_test(d) / d["n_test"]
        rows.append(r)
        for t in GRID:
            v = best_at(pts, t)
            if not np.isnan(v):
                curves.append(dict(data=d["data"], task=d["task"], k=d["k"], method=d["method"], seed=d["seed"],
                                   t=t, err=100 * v / n))
    R = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    R.to_csv(os.path.join(a.out, "x1_runs.csv"), index=False)
    key = ["family", "data", "task", "k"]
    agg = {"err_B": "median", "final": "median", "n": "first", "B": "first"}
    if "test" in R:
        agg["test"] = "median"
    if "t_star" in R:
        agg["t_star"] = "median"
        agg["planted"] = "median"
    M = R.groupby(key + ["method"]).agg({**agg, "seed": "size", "train_s": "median"}).reset_index()
    M = M.rename(columns={"seed": "runs"})
    M.to_csv(os.path.join(a.out, "x1_by_config.csv"), index=False)

    md = ["# X1: does the gradient buy anything at scale?", "",
          f"{len(R)} jobs ({len(errors)} failed). Errors are % of rows; medians over seeds. err@B is the "
          "training error at the job's CPU budget B (the gradient's time counts); final is the error at the "
          "end of the job (grad_full gets B seconds of ILS on top of its gradient time); t* is the time to "
          "reach the planted model's error.", ""]
    for fam in ["indep", "corr", "real"]:
        F = M[M.family == fam]
        if not len(F):
            continue
        piv = F.pivot_table(index=["data", "task", "k", "n", "B"], columns="method", values="err_B").reindex(
            columns=METHODS).reset_index()
        md += [f"## {fam}: training error at budget B (%)", "", table(piv), ""]
        if fam != "real" and "t_star" in F:
            pv = F.pivot_table(index=["data", "task"], columns="method", values="t_star").reindex(
                columns=METHODS).reset_index()
            reach = R[R.family == fam].assign(ok=lambda x: np.isfinite(x["t_star"])).pivot_table(
                index=["data", "task"], columns="method", values="ok", aggfunc="mean").reindex(columns=METHODS)
            md += [f"### {fam}: median seconds to reach the planted error (inf = most seeds never do)", "",
                   table(pv, ".2f"), "", "Fraction of seeds that reach it:", "", table(reach.reset_index(), ".2f"), ""]
            gt = F[F.method == "grad_full"][["data", "task", "train_s"]]
            md += ["grad_full gradient time (median s): " + ", ".join(
                f"{r.data}/{r.task} {r.train_s:.1f}" for r in gt.itertuples()), ""]
        if fam == "real" and "test" in F:
            pt = F.pivot_table(index=["data", "task", "k"], columns="method", values="test").reindex(
                columns=METHODS).reset_index()
            md += ["## real: test error of the final model (%)", "", table(pt), ""]
            pf = F.pivot_table(index=["data", "task", "k"], columns="method", values="final").reindex(
                columns=METHODS).reset_index()
            md += ["## real: training error at the end of the job (%)", "", table(pf), ""]

    # paired tests over configurations
    P = M.pivot_table(index=key, columns="method", values="err_B")
    out = []
    for m in METHODS:
        if m == "rand_ls" or m not in P or "rand_ls" not in P:
            continue
        sub = P[["rand_ls", m]].dropna()
        if not len(sub):
            continue
        dlt = sub[m] - sub["rand_ls"]
        w, l = int((dlt > 1e-9).sum()), int((dlt < -1e-9).sum())
        p = stats.wilcoxon(dlt[dlt.abs() > 1e-9]).pvalue if (w + l) >= 6 else np.nan
        out.append(dict(method=m, configs=len(sub), rand_ls_better=w, ties=len(sub) - w - l, method_better=l,
                        mean_diff_pct=float(dlt.mean()), wilcoxon_p=float(p)))
    if out:
        md += ["## rand_ls against each method at equal CPU time (err@B, over configurations)", "",
               table(pd.DataFrame(out), ".3g"), ""]
    if errors:
        md += ["## Failed jobs", ""] + [f"- {e.get('data')} {e.get('task')} k={e.get('k')} s={e.get('seed')} "
                                        f"{e.get('method')}: {e.get('error', '')[:150]}" for e in errors[:30]] + [""]

    C = pd.DataFrame(curves)
    if len(C):
        Cm = C.groupby(["data", "task", "k", "method", "t"])["err"].median().reset_index()
        Cm.to_csv(os.path.join(a.out, "x1_curves.csv"), index=False)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            panels = Cm[["data", "task", "k"]].drop_duplicates().sort_values(["data", "task", "k"]).values.tolist()
            nc = 6
            nr = int(np.ceil(len(panels) / nc))
            fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False)
            col = dict(zip(METHODS, ["#1f77b4", "#17becf", "#d62728", "#2ca02c", "#7f7f7f"]))
            for ax, (dname, task, k) in zip(axs.flat, panels):
                for m in METHODS:
                    s = Cm[(Cm.data == dname) & (Cm.task == task) & (Cm.k == k) & (Cm.method == m)]
                    if len(s):
                        ax.step(s.t, s.err, where="post", label=m, color=col[m], lw=1.3,
                                marker="o" if len(s) == 1 else None, ms=4)
                pl = R[(R.data == dname) & (R.task == task)]
                if "planted" in pl and pl["planted"].notna().any():
                    ax.axhline(pl["planted"].median(), color="k", ls=":", lw=0.8)
                ax.set_xscale("log")
                ax.set_title(f"{dname} {task} k={k}", fontsize=8)
                ax.tick_params(labelsize=7)
            for ax in axs.flat[len(panels):]:
                ax.axis("off")
            axs.flat[0].legend(fontsize=6)
            fig.supxlabel("CPU seconds (log)")
            fig.supylabel("training error % (median over seeds)")
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, "x1_curves.png"), dpi=110)
            md += ["![error over time](x1_curves.png)", ""]
        except Exception as e:  # noqa: BLE001
            md += [f"(no figure: {e!r})", ""]
    open(os.path.join(a.out, "X1.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
