"""Summary sections for the follow-up experiments (imported by summarize.py).

E4T     E4 theory: lower bound (Proposition 2), best DNF found on the exact distribution, E4's DNFs
E5B     predictive checklists and Logic of Hypotheses (in the E5 tables; here: against alpha-gates)
E6B     DL8.5 over mined / gradient-learned itemsets (in the E6 tables; here: the hybrid in focus)
E7B     augmented Lagrangian + repair for min-size clustering
E9B     train with K > k patterns, prune to k
E10H    the two-phase hybrid on the CV split (see also STATS)
E11     is the relaxation needed? same rounding/local search from cheaper starts
E12     size against accuracy (see STATS)
E13     stronger local search (swap/permutation moves, ILS) at equal time, gradient vs random start
E14     alpha-gates in concept learning vs rule lists
BOUNDS  Gurobi: why the bound is 0, local certificates, decomposition lower bound
STATS   significance tests, size against accuracy (stats.py)
"""
from __future__ import annotations

import glob
import math
import os

import numpy as np
import pandas as pd

import summarize as S

DS, CIRC = S.DS, S.CIRC
md, jl, jfile, table, save = S.md, S.jl, S.jfile, S.table, S.save


def _cname(task, soft):
    return f"{task}{'-soft' if soft else ''}"


def refs(R):
    """Per circuit: E2 gradient best, HiGHS 1 h, Gurobi 20 min, E3 HiGHS warm (training errors)."""
    g = jl(os.path.join(R, "e2g", "*.jsonl"))
    out = {}
    for ds in DS:
        for task, soft in CIRC:
            tag = f"{ds}_{task}{'_soft' if soft else ''}"
            r = {}
            if len(g):
                sub = g[(g.dataset == ds) & (g.task == task) & (g.soft.fillna(False) == soft)]
                if len(sub):
                    r["grad_e2"] = float((sub.polished_loss * sub.n_examples).round().min())
            h = jfile(os.path.join(R, "e2", f"{tag}.json"))
            if h:
                r["highs"] = h.get("error")
            q = jfile(os.path.join(R, "e2_grb", f"{tag}.json"))
            if q and q.get("obj") is not None:
                r["gurobi"] = q["obj"]
                r["gurobi_opt"] = q.get("proved_optimal")
            w = jfile(os.path.join(R, "e3", tag, "warm.json"))
            if w:
                r["highs_warm"] = w.get("error")
            vals = [v for k_, v in r.items() if k_ in ("highs", "gurobi", "highs_warm") and v is not None]
            r["mip_best"] = min(vals) if vals else None
            out[tag] = r
    return out


# ---------------------------------------------------------------------------- E4T
def e4t(R):
    md("## E4T — why alpha-gates beat DNFs on balanced m-of-n concepts")
    import importlib.util
    spec = importlib.util.spec_from_file_location("e4_theory", os.path.join(os.path.dirname(__file__), "e4_theory.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        mod.report(R, S.OUTDIR)
    md(open(os.path.join(S.OUTDIR, "E4_theory.md")).read())


# ---------------------------------------------------------------------------- E5B / E6B
def e5b(R):
    md("## E5B — predictive checklists and Logic of Hypotheses")
    p = os.path.join(S.OUTDIR, "e5_test_acc.csv")
    if not os.path.exists(p):
        md("(run E5 first)")
        return
    acc = pd.read_csv(p).set_index("dataset")
    cols = [c for c in ("checklist", "loh5", "loh64", "grad-exact-cl-soft", "grad-exact-cl", "grad-exact-rl", "ripper")
            if c in acc]
    md("Mean test accuracy (%), 10-fold CV:")
    t = acc[cols].copy()
    t.loc["mean"] = t.mean()
    md(table(t.reset_index(), floatfmt=".1f"))
    e12 = jl(os.path.join(R, "e12", "*.jsonl"))
    if len(e12) and "kk" in e12 and "checklist" in acc:
        k1 = e12[(e12.kk == 1) & (e12.soft.fillna(False)) & e12.test_loss_final.notna()]
        if len(k1):
            sel = k1.loc[k1.groupby(["dataset", "fold"]).polished_loss.idxmin()]
            a1 = 100 * (1 - sel.groupby("dataset").test_loss_final.mean())
            both = pd.concat([acc["checklist"], a1.rename("alpha_k1")], axis=1).dropna()
            md(f"One alpha-gate (gradient, k = 1, the same model class as a checklist) against the checklist MIP: "
               f"mean {both.alpha_k1.mean():.2f} vs {both.checklist.mean():.2f}; better on "
               f"{int((both.alpha_k1 > both.checklist + 1e-9).sum())}, worse on {int((both.alpha_k1 < both.checklist - 1e-9).sum())} "
               f"of {len(both)} datasets.")
    fails = jl(os.path.join(R, "e5", "*_checklist.jsonl"))
    if len(fails) and "mip_gap" in fails:
        md(f"Checklist MIP proved optimal (gap 0) on {int((fails.mip_gap.fillna(1) <= 1e-9).sum())} of {int(fails.mip_gap.notna().sum())} folds.")


def e6b(R):
    md("## E6B — DL8.5 over mined and over gradient-learned itemsets (hybrid)")
    p = os.path.join(S.OUTDIR, "e6_test_acc.csv")
    q = os.path.join(S.OUTDIR, "e6_train_acc.csv")
    if not os.path.exists(p):
        md("(run E6 first)")
        return
    te = pd.read_csv(p).set_index("dataset")
    tr = pd.read_csv(q).set_index("dataset") if os.path.exists(q) else None
    cols = [c for c in ("dl85-d2", "dl85-d2-pairs", "dl85-d2-mined3", "pdt2-grad", "dl85-d2-grad", "dl85-d2-grad-pairs",
                        "pdt3-grad", "dl85-d3", "dl85-d3-grad") if c in te]
    rows = []
    for c in cols:
        rows.append(dict(method=c, train_acc=tr[c].mean() if tr is not None and c in tr else None, test_acc=te[c].mean()))
    md(table(pd.DataFrame(rows), floatfmt=".2f"))
    df = jl(os.path.join(R, "e6", "*_dl85-d*-grad*.jsonl"))
    if len(df) and "itemset_tests" in df:
        md("Gradient itemsets used as node tests by DL8.5 (of all internal nodes): " +
           ", ".join(f"{m}: {s.itemset_tests.sum() / max(1, s.n_internal.sum()):.0%}"
                     for m, s in df.dropna(subset=["n_internal"]).groupby("method")))


# ---------------------------------------------------------------------------- E7B
def e7b(R):
    md("## E7B — augmented Lagrangian and feasibility repair (min-size clustering)")
    d = jl(os.path.join(R, "e7b", "*.jsonl"))
    old = jl(os.path.join(R, "e7", "*_grad.jsonl"))
    if not len(d):
        md("(no runs)")
        return
    if len(old):
        old = old[old.method == "exact-lagrangian"]
        d = pd.concat([d, old], ignore_index=True)
    d["objective"] = d.get("objective", "cp2019")
    d["objective"] = d["objective"].fillna("cp2019")
    d["feasible"] = d.feasible.astype(bool)
    best = d.sort_values(["feasible", "errors"], ascending=[False, True]) \
        .groupby(["dataset", "k", "min_frac", "objective", "method"]).head(1)
    piv = best.pivot_table(index=["dataset", "k", "min_frac", "objective"], columns="method",
                           values=["errors", "feasible"], aggfunc="first")
    G = []
    for f in glob.glob(os.path.join(R, "e7", "*_grb.json")):
        r = jfile(f)
        if r:
            G.append(dict(dataset=r["dataset"], k=r["k"], min_frac=r["min_frac"],
                          objective="desc" if r.get("lam") else "cp2019", grb_errors=r.get("errors")))
    rows = []
    for (obj, k), sub in best.groupby(["objective", "k"]):
        for m, s2 in sub.groupby("method"):
            rows.append(dict(objective=obj, k=k, method=m, settings=len(s2), feasible=int(s2.feasible.sum()),
                             mean_errors_feasible=s2[s2.feasible].errors.mean()))
    T = pd.DataFrame(rows)
    save(T, "e7b_summary.csv", R)
    md("Best of 5 seeds per setting; feasible = every cluster covers at least the minimum size:")
    md(table(T, floatfmt=".1f"))
    if G:
        G = pd.DataFrame(G)
        b = best[best.method == "exact-auglag"].merge(G, on=["dataset", "k", "min_frac", "objective"])
        f = b[b.feasible & b.grb_errors.notna()]
        md(f"Augmented Lagrangian (feasible) against Gurobi errors: better {int((f.errors < f.grb_errors).sum())}, "
           f"equal {int((f.errors == f.grb_errors).sum())}, worse {int((f.errors > f.grb_errors).sum())} of {len(f)}.")
    save(best.drop(columns=[c for c in ("model",) if c in best]), "e7b_best.csv", R)


# ---------------------------------------------------------------------------- E9B
def e9b(R):
    md("## E9B — train with K > 5 patterns, prune back to 5")
    d = jl(os.path.join(R, "e9b", "*.jsonl"))
    if not len(d):
        md("(no runs)")
        return
    d["ratio"] = d.final_loss / d.planted_error
    t = d.groupby(["N", "task", "K"]).agg(runs=("seed", "size"), final_over_planted=("ratio", "mean"),
                                          recovered=("recovered", "mean"), secs=("total_s", "mean")).reset_index()
    save(t, "e9b_prune.csv", R)
    md("final_over_planted: training error of the final 5-pattern model / error of the planted model "
       "(1 = as good as the truth); recovered: planted terms found exactly (of 5). K = 5 is the direct run.")
    md(table(t, floatfmt=".2f"))


# ---------------------------------------------------------------------------- E11
def e11(R):
    md("## E11 — is the relaxation needed? The same rounding and local search from cheaper starts")
    d = jl(os.path.join(R, "e11", "*.jsonl"))
    if not len(d) or "polished_loss" not in d:
        md("(no runs)")
        return
    d = d[d.polished_loss.notna()].copy()
    d["tag"] = d.dataset + "_" + d.task + np.where(d.soft, "_soft", "")
    rows = []
    for tag, sub in d.groupby("tag"):
        n = sub.n.iloc[0]
        r = dict(tag=tag, dataset=sub.dataset.iloc[0], circuit=_cname(sub.task.iloc[0], bool(sub.soft.iloc[0])), n=n)
        for st, s2 in sub.groupby("start"):
            s10 = s2[s2.seed < 10]
            r[f"{st}_pol"] = s10.polished_loss.min()
            r[f"{st}_plus"] = s10.plus_loss.min()
            r[f"{st}_s"] = s10.total_s.sum()
        g = sub[(sub.start == "grad1000") & (sub.seed < 10)]
        rnd = sub[sub.start == "random"].sort_values("seed")
        if len(g) and len(rnd):
            budget = g.total_s.sum()
            within = rnd[rnd.total_s.cumsum() <= budget]
            r["random_timematched_n"] = len(within)
            r["random_timematched_plus"] = within.plus_loss.min() if len(within) else None
        rows.append(r)
    T = pd.DataFrame(rows)
    save(T, "e11_ablation.csv", R)
    starts = [s for s in ("grad1000", "grad100", "grad10", "init", "random") if f"{s}_pol" in T]
    summ = []
    common = T.dropna(subset=[f"{st}_pol" for st in starts])  # circuits where every start has run
    for st in starts:
        x = common
        summ.append(dict(start=st, circuits=len(x),
                         mean_pct_polished=100 * (x[f"{st}_pol"] / x.n).mean(),
                         mean_pct_plus=100 * (x[f"{st}_plus"] / x.n).mean(),
                         le_grad1000_polished=int((x[f"{st}_pol"] <= x.grad1000_pol).sum()),
                         le_grad1000_plus=int((x[f"{st}_plus"] <= x.grad1000_plus).sum()),
                         total_s=x[f"{st}_s"].median()))
    if "random_timematched_plus" in T:
        x = common.dropna(subset=["random_timematched_plus", "grad1000_plus"])
        summ.append(dict(start="random, time-matched", circuits=len(x),
                         mean_pct_plus=100 * (x.random_timematched_plus / x.n).mean(),
                         le_grad1000_plus=int((x.random_timematched_plus <= x.grad1000_plus).sum())))
    md("Best of 10 seeds per circuit (65 circuits); % training error averaged over circuits; le_grad1000: circuits "
       "where the start does at least as well as the full gradient start. polished = 1-flip polish (E2 pipeline); "
       "plus = then swap/permutation moves. Time-matched random: as many random restarts as fit in the time of "
       "the 10 gradient runs.")
    md(table(pd.DataFrame(summ), floatfmt=".2f"))
    big = T[T.n >= 3000]
    if len(big) and "random_pol" in big:
        md(f"Large datasets (krkp, mush, spli): random start + polish {100 * (big.random_pol / big.n).mean():.2f} % vs "
           f"gradient {100 * (big.grad1000_pol / big.n).mean():.2f} % mean training error.")


# ---------------------------------------------------------------------------- E13
def e13(R):
    md("## E13 — swap/permutation moves and iterated local search (150 s per run)")
    d = jl(os.path.join(R, "e13", "*.jsonl"))
    if not len(d) or "ils_loss" not in d:
        md("(no runs)")
        return
    d = d[d.ils_loss.notna()].copy()
    d["tag"] = d.dataset + "_" + d.task + np.where(d.soft, "_soft", "")
    ref = refs(R)
    rows = []
    for tag, sub in d.groupby("tag"):
        r = dict(tag=tag, dataset=sub.dataset.iloc[0], circuit=_cname(sub.task.iloc[0], bool(sub.soft.iloc[0])), n=sub.n.iloc[0])
        for st, s2 in sub.groupby("start"):
            r[f"{st}_polished"] = s2.polished_loss.min()
            r[f"{st}_plus"] = s2.plus_loss.min()
            r[f"{st}_ils"] = s2.ils_loss.min()
            r[f"{st}_ils_median"] = s2.ils_loss.median()
        r.update({k_: v for k_, v in ref.get(tag, {}).items() if k_ in ("grad_e2", "highs", "gurobi", "gurobi_opt", "mip_best")})
        rows.append(r)
    T = pd.DataFrame(rows)
    save(T, "e13_ils.csv", R)
    md(table(T[[c for c in ("tag", "n", "grad_polished", "grad_plus", "grad_ils", "random_ils", "grad_e2", "highs", "gurobi",
                            "gurobi_opt") if c in T]], floatfmt=".0f"))
    lines = []
    for st in ("grad", "random"):
        c = f"{st}_ils"
        if c not in T:
            continue
        for refc in ("grad_e2", "mip_best", "gurobi"):
            if refc not in T:
                continue
            x = T.dropna(subset=[c, refc])
            lines.append(f"ILS from {st} start vs {refc}: better {int((x[c] < x[refc]).sum())}, equal {int((x[c] == x[refc]).sum())}, "
                         f"worse {int((x[c] > x[refc]).sum())} (of {len(x)})")
    if "grad_ils" in T and "random_ils" in T:
        x = T.dropna(subset=["grad_ils", "random_ils"])
        for lab, sub in (("N < 3000", x[x.n < 3000]), ("N >= 3000", x[x.n >= 3000])):
            lines.append(f"{lab}: gradient start vs random start (ILS, best of 10): better {int((sub.grad_ils < sub.random_ils).sum())}, "
                         f"equal {int((sub.grad_ils == sub.random_ils).sum())}, worse {int((sub.grad_ils > sub.random_ils).sum())}")
    if "gurobi_opt" in T:
        x = T[T.gurobi_opt.fillna(False).astype(bool)]
        if len(x):
            lines.append(f"Circuits with a Gurobi-proved optimum: ILS (either start) reaches it on "
                         f"{int((x[['grad_ils', 'random_ils']].min(axis=1) <= x.gurobi).sum())} of {len(x)}")
    md("\n".join(f"- {l_}" for l_ in lines))


# ---------------------------------------------------------------------------- E14
def e14(R):
    md("## E14 — alpha-gates in concept learning vs rule lists")
    d = jl(os.path.join(R, "e14", "*.jsonl"))
    if not len(d) or "hard" not in d:
        md("(no runs)")
        return
    d = d[d.hard.notna()]
    rows = []
    for _, r in d.iterrows():
        for v in ("hard", "soft_from_hard", "soft"):
            x = r[v]
            rows.append(dict(dataset=r.dataset, task=r.task, seed=r.seed, fold=r.fold, variant=v,
                             train_err=x["train_err"], test_err=x["test_err"], literals=x["size"]["n_literals"],
                             frac_and=x.get("frac_and"), frac_rows_partial=x.get("frac_rows_partial")))
    D = pd.DataFrame(rows)
    per = D.groupby(["task", "variant", "dataset"]).agg(train=("train_err", "mean"), test=("test_err", "mean"),
                                                         lit=("literals", "mean"), frac_and=("frac_and", "mean"),
                                                         partial=("frac_rows_partial", "mean")).reset_index()
    T = per.groupby(["task", "variant"]).agg(train_acc=("train", lambda v: 100 * (1 - v.mean())),
                                              test_acc=("test", lambda v: 100 * (1 - v.mean())),
                                              literals=("lit", "mean"), frac_and_gates=("frac_and", "mean"),
                                              rows_by_partial_match=("partial", "mean")).reset_index()
    save(T, "e14_alpha.csv", R)
    md("Means over datasets (5 seeds x 10 folds each). frac_and_gates: share of active alpha-gates with alpha = "
       "#items (plain itemsets); rows_by_partial_match: share of training rows decided by a gate that fires "
       "with some selected item absent.")
    md(table(T, floatfmt=".2f"))
    w = per.pivot_table(index=["task", "dataset"], columns="variant", values=["train", "test"])
    for task in ("cl", "rl"):
        if task not in w.index.get_level_values(0):
            continue
        x = w.loc[task]
        g = (x[("train", "soft_from_hard")] - x[("train", "hard")]) * 100
        t = (x[("test", "soft_from_hard")] - x[("test", "hard")]) * 100
        md(f"{task}: alpha-gates warm-started from the itemset model lower the training error by {-g.mean():.2f} points "
           f"and change the test error by {t.mean():+.2f} points (test better on {int((t < -1e-9).sum())}, worse on "
           f"{int((t > 1e-9).sum())} of {len(t)} datasets).")


# ---------------------------------------------------------------------------- BOUNDS
def bounds(R):
    md("## BOUNDS — MIP lower bounds, local certificates and an imposed decomposition bound")
    md("Why Gurobi's and HiGHS's bounds stay at 0: the LP relaxation of every formulation reaches 0 errors with "
       "fractional selections (cl, k >= 2: every A, S and cover variable at 1/2 satisfies the linking constraints, "
       "a positive row reaches output 1 through two half-covered patterns, a negative row stays at 0), and "
       "cuts do not close this, so the bound rises only through branching.")
    zero, pos, tot = 0, 0, 0
    for f in glob.glob(os.path.join(R, "e2_grb", "*.json")) + glob.glob(os.path.join(R, "e3_grb", "*", "warm.json")):
        if f.endswith(".model.json"):
            continue
        r = jfile(f)
        if r and r.get("obj") is not None:
            tot += 1
            b = r.get("bound") or 0.0
            zero += b < 0.5
            pos += b >= 0.5
    if tot:
        md(f"Gurobi runs of E2 and E3 (classification circuits): final bound < 1 error on {zero} of {tot}, >= 1 on {pos}.")
    c = jl(os.path.join(R, "grb_bounds", "cert.jsonl"))
    if len(c):
        c["status_name"] = c.status.map({2: "optimal", 9: "time limit", 3: "infeasible"}).fillna(c.status.astype(str))
        t = c.groupby("radius").agg(circuits=("tag", "size"), certified=("certified", "sum"), improved=("improved", "sum"),
                                    timeout=("status", lambda s: int((s == 9).sum())),
                                    median_s=("runtime", "median")).reset_index()
        md("Local certificates around the E3 gradient model (Gurobi, Hamming ball, 5 min): certified = no better "
           "model within the radius (proved); improved = the MIP found a better model inside the ball.")
        md(table(t, floatfmt=".0f"))
        save(c.drop(columns=[x for x in ("trajectory",) if x in c]), "bounds_cert.csv", R)
    lb = jl(os.path.join(R, "grb_bounds", "lbdec.jsonl"))
    if len(lb):
        ref = refs(R)
        lb["best_known"] = lb.tag.map(lambda t: min([v for v in (ref.get(t, {}).get("mip_best"), ref.get(t, {}).get("grad_e2"))
                                                     if v is not None] or [np.nan]))
        e3w = {t: jfile(os.path.join(R, "e3_grb", t, "warm.json")) or {} for t in lb.tag}
        lb["e3grb_obj"] = lb.tag.map(lambda t: e3w[t].get("obj"))
        lb["e3grb_bound"] = lb.tag.map(lambda t: e3w[t].get("bound"))
        lb = lb.rename(columns={"model_loss": "warm_loss"})
        for c_ in ("obj", "bound", "e3grb_obj", "e3grb_bound"):
            lb[c_] = lb[c_].astype(float).round(1)
        cols = ["tag", "lb_dup", "lb_dec", "blocks_proved", "n_blocks", "warm_loss", "obj", "bound",
                "e3grb_obj", "e3grb_bound", "best_known", "proved_optimal", "runtime"]
        md("Decomposition bound (blocks of 40 similar rows, each solved to optimality or its bound kept), imposed as "
           "objective >= LB on a Gurobi MIP warm-started from the E3 gradient model (5 min). lb_dup: conflicting-duplicates "
           "bound; warm_loss: training errors of the warm start; obj/bound: this run; e3grb_obj/e3grb_bound: the E3 "
           "Gurobi warm run without the imposed bound (10 min); best_known: best of E2 gradient, HiGHS and Gurobi.")
        md(table(lb[[x for x in cols if x in lb]], floatfmt=".1f"))
        po = lb.proved_optimal.fillna(False).astype(bool)
        nz = lb.obj.fillna(0) > 0.5
        md(f"LB > 0 on {int((lb.lb_dec > 0).sum())} of {len(lb)} circuits (above the duplicates bound on "
           f"{int((lb.lb_dec > lb.lb_dup + 0.5).sum())}). Gurobi proved optimality on {int(po.sum())}, all with 0 errors "
           f"({int((po & nz).sum())} with errors > 0), so the imposed bound proved no non-trivial optimum. Final bound "
           f"higher than in the E3 run on {int((lb.bound > lb.e3grb_bound + 0.5).sum())}, lower on "
           f"{int((lb.bound < lb.e3grb_bound - 0.5).sum())}.")
        save(lb.drop(columns=[x for x in ("trajectory", "block_values") if x in lb]), "bounds_lbdec.csv", R)
    cu = jl(os.path.join(R, "grb_bounds", "cutoff.jsonl"))
    if len(cu):
        md("Cutoff test (cold Gurobi MIP, 20 min, objective cutoff = best known - 1, on the small-data circuits not "
           "proved optimal with best known > 0; best known = min over E2 gradient, E13 ILS, HiGHS and Gurobi): "
           f"proved no better model on {int(cu.proved_no_better.sum())}, found a better one on "
           f"{int(cu.found_better.sum())}, undecided on {int(len(cu) - cu.proved_no_better.sum() - cu.found_better.sum())} "
           f"of {len(cu)} (no feasible solution below the cutoff found on {int((cu.sol_count == 0).sum())}).")
        fb = cu[cu.found_better.astype(bool)]
        if len(fb):
            md(table(fb[["tag", "best_known", "obj", "bound", "proved_optimal", "runtime"]], floatfmt=".1f"))
        save(cu, "bounds_cutoff.csv", R)


# ---------------------------------------------------------------------------- STATS
def stats_section(R):
    import importlib.util
    spec = importlib.util.spec_from_file_location("stats_mod", os.path.join(os.path.dirname(__file__), "stats.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT.clear()
    mod.e5_tests(S.OUTDIR)
    mod.e10_tests(R, S.OUTDIR)
    mod.size_vs_acc(R, S.OUTDIR)
    for line in mod.OUT:
        md(line)


SECTIONS = {"E4T": e4t, "E5B": e5b, "E6B": e6b, "E7B": e7b, "E9B": e9b, "E11": e11, "E13": e13, "E14": e14,
            "BOUNDS": bounds, "STATS": stats_section}
