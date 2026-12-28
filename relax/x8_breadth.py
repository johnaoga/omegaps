#!/usr/bin/env python3
"""X8: back the breadth claim -- CNF rules, scoring systems and learned thresholds, one table each.

All on the omegaps 10-fold CV (stratified, seed 42); every job = (part, dataset, fold).

cnf    (13 CP4IM sets) k = 5
       dnf-ls   : CL (DNF) by local search, best of 3 seeds x 10 s (Rust)
       cnf-ls   : CNF = CL on (1-X, 1-y) (module breadth), same search
       cnf-grad : exact relaxation (CL closed form on the complemented data), 1000 epochs, T1
                  rounding (checked), then 10 s of local search; also checks that the direct CNF
                  closed form equals 1 - CL form on random and trained parameters
score  (13 CP4IM sets) weights in {0..3}, at most 10 weighted items, alpha in {0..30}
       score-ls  : local search, best of 3 seeds x 10 s
       gate-ls   : the same with weights in {0, 1} (an alpha-gate / checklist, at most 10 items)
       score-grad: exact relaxation (score DP), 500 epochs, lam 0.5 per weighted item, T1
                   rounding (checked), repair to 10 items, 10 s of local search
       lr-round  : L1 logistic regression, top 10 positive coefficients rounded to {1..3},
                   best alpha on training data (the rounding baseline of Ustun & Rudin)
       lr        : L1 logistic regression, unrestricted (reference)
thresh (14 numeric X6 sets, raw features from OpenML) k = 5, cuts = training deciles
       thr-ls    : learned thresholds by local search, best of 3 seeds x 10 s
       thr-grad  : exact relaxation, 1000 epochs, T1 rounding (checked), 10 s local search
       items-ls  : CL on the X6 quintile items (data/x6), Rust local search, best of 3 x 10 s
       cart3, cart5 : sklearn trees on the raw features

  python relax/x8_breadth.py --list
  python relax/x8_breadth.py --index 0 --out results/x8
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from omegaps_relax import breadth as BR  # noqa: E402
from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
NUMERIC = ["pima", "ionosphere", "sonar", "breast-w", "wdbc", "spambase", "banknote", "blood", "phoneme",
           "qsar", "haberman", "climate", "kc1", "pc1"]
BUDGET, SEEDS = 10.0, 3
# F4 (--equal-time): every job first fits the gradient variant (fit + T1 rounding, T_fit seconds)
# and sets T = max(SEEDS * BUDGET, T_fit + BUDGET); the gradient variant polishes until T and every
# local-search method gets T in total (SEEDS restarts of T / SEEDS). score-ls-kick adds F1 gate kicks.
EQUAL = False


def equal_T(t_fit):
    return max(SEEDS * BUDGET, t_fit + BUDGET)


def jobs():
    J = [dict(part=p, dataset=d, fold=f) for p in ("cnf", "score") for d in CP4IM for f in range(10)]
    J += [dict(part="thresh", dataset=d, fold=f) for d in NUMERIC for f in range(10)]
    return J


def best_rust(path, test, k=5, budget=BUDGET, seeds=SEEDS, start="random"):
    best = None
    for s in range(seeds):
        r = LS.run_ls(path, "cl", k=k, moves="full", start=start, budget=budget, seed=s, test_data=[test])
        if best is None or r["best_obj"] < best["best_obj"]:
            best = r
    return best


def rust_row(r, n_tr, n_te, secs):
    return dict(train_err=r["best_err"], test_err=r["test"][0]["errors"], train_acc=1 - r["best_err"] / n_tr,
                test_acc=1 - r["test"][0]["errors"] / n_te, literals=r["literals"], secs=secs, model=r["model"]["items"],
                S=r["model"].get("S"))


def part_cnf(j, X, y, Xtr, ytr, Xte, yte, tmp):
    out = []
    p = {}
    for tag, (a, b) in dict(tr=(Xtr, ytr), te=(Xte, yte), ctr=(1 - Xtr, 1 - ytr), cte=(1 - Xte, 1 - yte)).items():
        p[tag] = os.path.join(tmp, tag + ".ombp")
        LS.write_ombp(p[tag], a, b)
    # gradient on the CNF relaxation
    t0 = time.time()
    m = X.shape[1]
    spec = T.Spec("cl", m, k=5)
    Xc, yc = (1 - Xtr).astype(np.float64), (1 - ytr).astype(np.float64)
    th, _ = TR.fit(spec, Xc, yc, method="exact", seed=j["fold"], epochs=1000, lr=0.1, param="logit",
                   init="prototype", item_scale=0.3)
    F_cl = float(T.expected_loss(spec, th, torch.as_tensor(Xc), torch.as_tensor(yc)))
    F_cnf = BR.cnf_F(th["A"], th["S"], Xtr, ytr)
    g = torch.Generator().manual_seed(j["fold"])
    rnd = {"A": torch.rand((5, m), generator=g, dtype=torch.float64), "S": torch.rand(5, generator=g, dtype=torch.float64)}
    id_gap = max(abs(F_cl - F_cnf), abs(float(T.expected_loss(spec, rnd, torch.as_tensor(Xc), torch.as_tensor(yc)))
                                         - BR.cnf_F(rnd["A"], rnd["S"], Xtr, ytr)))
    w, f0, f1 = TR.round_t1(spec, th, Xc, yc, check=True)
    t1_err = T.discrete_loss(spec, w, Xc, yc)
    pred = BR.cnf_predict(w["A"], w["S"], Xtr)
    assert int((pred != ytr.astype(bool)).sum()) == t1_err
    t_fit = time.time() - t0
    Tb = equal_T(t_fit) if EQUAL else None
    r = LS.run_ls(p["ctr"], "cl", k=5, moves="full", start=w, budget=(Tb - t_fit) if EQUAL else BUDGET, seed=0,
                  test_data=[p["cte"]])
    row = rust_row(r, len(ytr), len(yte), time.time() - t0)
    row.update(method="cnf-grad", F_theta=F_cnf, F_round=f1, t1_err=t1_err, identity_gap=id_gap, fit_s=t_fit,
               T=Tb)
    out.append(row)
    for meth, (tr, te) in (("dnf-ls", ("tr", "te")), ("cnf-ls", ("ctr", "cte"))):
        t0 = time.time()
        r = best_rust(p[tr], p[te], budget=Tb / SEEDS if EQUAL else BUDGET)
        out.append(dict(method=meth, T=Tb, **rust_row(r, len(ytr), len(yte), time.time() - t0)))
    return out


def part_score(j, X, y, Xtr, ytr, Xte, yte, tmp):
    from sklearn.linear_model import LogisticRegression
    out = []
    # gradient
    t0 = time.time()
    keep = np.flatnonzero(Xtr.any(0) & ~Xtr.all(0))
    R = BR.ScoreRelax(Xtr[:, keep], ytr, W=3, A=30, lam=0.5)
    PW, PA, F_theta = R.fit(seed=j["fold"])
    fit_s = time.time() - t0
    wk, a, f0, f1 = R.round_t1(PW, PA)
    w = np.zeros(X.shape[1], np.int64)
    w[keep] = wk
    L = BR.ScoreLS(Xtr, ytr, W=3, cap=10, A=30, lam=0.5, rng=np.random.default_rng(0))
    assert abs(L.obj(w, a) - f1) < 1e-6 * max(1, f1), (L.obj(w, a), f1)
    t1_err, t1_nnz = L.errors(w, a), int((w > 0).sum())
    L.lam = 0.0
    t_fit = time.time() - t0
    Tb = equal_T(t_fit) if EQUAL else None
    w, a, v, trace, it = L.run(w, a, (Tb - t_fit) if EQUAL else BUDGET)
    out.append(dict(method="score-grad", train_err=v, test_err=BR.ScoreLS(Xte, yte, W=3).errors(w, a),
                    literals=int((w > 0).sum()), points=int(w.sum()), alpha=a, F_theta=F_theta, F_round=f1,
                    t1_err=t1_err, t1_nnz=t1_nnz, fit_s=fit_s, iters=it, secs=time.time() - t0, T=Tb,
                    weights={int(i): int(w[i]) for i in np.flatnonzero(w)}))
    variants = (("score-ls", 3, False), ("gate-ls", 1, False))
    if EQUAL:
        variants += (("score-ls-kick", 3, True), ("gate-ls-kick", 1, True))
    for meth, W, kick in variants:
        t0 = time.time()
        best = None
        for s in range(SEEDS):
            L = BR.ScoreLS(Xtr, ytr, W=W, cap=10, A=30, rng=np.random.default_rng(s))
            L.kick = kick
            w, a, v, trace, it = L.run(*L.random_start(), Tb / SEEDS if EQUAL else BUDGET)
            if best is None or v < best[2]:
                best = (w, a, v, it)
        w, a, v, it = best
        out.append(dict(method=meth, train_err=v, test_err=BR.ScoreLS(Xte, yte, W=W).errors(w, a),
                        literals=int((w > 0).sum()), points=int(w.sum()), alpha=a, iters=it, secs=time.time() - t0,
                        T=Tb, weights={int(i): int(w[i]) for i in np.flatnonzero(w)}))
    # logistic baselines
    t0 = time.time()
    lr = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=2000).fit(Xtr, ytr)
    out.append(dict(method="lr", train_err=int((lr.predict(Xtr) != ytr).sum()), test_err=int((lr.predict(Xte) != yte).sum()),
                    literals=int((lr.coef_ != 0).sum()), secs=time.time() - t0))
    c = lr.coef_[0]
    top = [i for i in np.argsort(-c)[:10] if c[i] > 0]
    w = np.zeros(X.shape[1], np.int64)
    if top:
        w[top] = np.clip(np.round(3 * c[top] / c[top].max()), 1, 3).astype(np.int64)
    L = BR.ScoreLS(Xtr, ytr, W=3, cap=10, A=30)
    a, e = L.best_alpha(w)
    out.append(dict(method="lr-round", train_err=e, test_err=BR.ScoreLS(Xte, yte, W=3).errors(w, a),
                    literals=int((w > 0).sum()), points=int(w.sum()), alpha=a, secs=time.time() - t0))
    for r in out:
        r["train_acc"] = 1 - r["train_err"] / len(ytr)
        r["test_acc"] = 1 - r["test_err"] / len(yte)
    return out


def load_raw(name, cache_dir="data/x6raw"):
    """Raw features and labels; cached as .npz (concurrent fetch_openml calls on a shared cache
    delete each other's files). Fill the cache first: python relax/x8_breadth.py --cache-raw"""
    cp = os.path.join(cache_dir, name + ".npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["X"], z["y"]
    from x6_data import DATASETS, fetch
    oname, ver, pos = DATASETS[name]
    b = fetch(oname, ver)
    t = b.target.astype(str).str.strip("'\" ")
    y = (pos(t) if callable(pos) else (t == pos)).to_numpy().astype(np.uint8)
    Xr = b.data.apply(lambda s: s.astype(float) if s.dtype.kind in "biuf" else s.cat.codes.astype(float)
                      if hasattr(s, "cat") else s.astype(float)).to_numpy(dtype=float)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(cp + ".tmp.npz", X=Xr, y=y)
    os.replace(cp + ".tmp.npz", cp)
    return Xr, y


def part_thresh(j, Xr, y, folds, tmp):
    from sklearn.tree import DecisionTreeClassifier
    Xb, yb = D.load_dat(os.path.join("data/x6", j["dataset"] + ".dat"))
    assert (yb == y).all()
    tr = np.concatenate([folds[i] for i in range(10) if i != j["fold"]])
    te = folds[j["fold"]]
    Rtr, Rte, ytr, yte = Xr[tr].copy(), Xr[te].copy(), y[tr], y[te]
    med = np.nanmedian(Rtr, 0)
    for R_ in (Rtr, Rte):
        bad = np.isnan(R_)
        R_[bad] = np.take(med, np.nonzero(bad)[1])
    cuts = BR.make_cuts(Rtr, K=9)
    Ztr, Zte = BR.sat_tensor(Rtr, cuts), BR.sat_tensor(Rte, cuts)
    out = []

    def lits(idx, s):
        return int(((idx > 0) & s[:, None]).sum())

    t0 = time.time()
    R = BR.ThreshRelax(Ztr, ytr, k=5)
    PI, S, F_theta = R.fit(j["fold"], Ztr, ytr)
    fit_s = time.time() - t0
    idx, sw, f0, f1 = R.round_t1(PI, S)
    L = BR.ThreshLS(Ztr, ytr, k=5, rng=np.random.default_rng(0))
    t1_err = L.errors(idx, sw)
    assert abs(t1_err - f1) < 1e-6 * max(1, f1), (t1_err, f1)
    t_fit = time.time() - t0
    Tb = equal_T(t_fit) if EQUAL else None
    idx, sw, v, trace, it = L.run(idx, sw, (Tb - t_fit) if EQUAL else BUDGET)
    out.append(dict(method="thr-grad", train_err=v, test_err=L.errors(idx, sw, Zte, yte), literals=lits(idx, sw),
                    F_theta=F_theta, F_round=f1, t1_err=t1_err, fit_s=fit_s, secs=time.time() - t0, T=Tb,
                    model=[[(int(f), int(c)) for f, c in enumerate(r) if c] for r in idx], S=sw.tolist()))
    t0 = time.time()
    best = None
    for s in range(SEEDS):
        L = BR.ThreshLS(Ztr, ytr, k=5, rng=np.random.default_rng(s))
        idx, sw, v, trace, it = L.run(*L.random_start(), Tb / SEEDS if EQUAL else BUDGET)
        if best is None or v < best[2]:
            best = (idx, sw, v)
    idx, sw, v = best
    out.append(dict(method="thr-ls", train_err=v, test_err=L.errors(idx, sw, Zte, yte), literals=lits(idx, sw),
                    secs=time.time() - t0, T=Tb, model=[[(int(f), int(c)) for f, c in enumerate(r) if c] for r in idx],
                    S=sw.tolist()))
    # items
    t0 = time.time()
    p1, p2 = os.path.join(tmp, "tr.ombp"), os.path.join(tmp, "te.ombp")
    src, _ = D.load_source(os.path.join("data/x6", j["dataset"] + ".dat"))
    Btr, Bte = src.encode(tr, te) if hasattr(src, "encode") else (Xb[tr], Xb[te])  # audit A3: train-only bins
    LS.write_ombp(p1, Btr, ytr)
    LS.write_ombp(p2, Bte, yte)
    r = best_rust(p1, p2, budget=Tb / SEEDS if EQUAL else BUDGET)
    out.append(dict(method="items-ls", T=Tb, **rust_row(r, len(ytr), len(yte), time.time() - t0)))
    for d in (3, 5):
        t0 = time.time()
        c = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Rtr, ytr)
        out.append(dict(method=f"cart{d}", train_err=int((c.predict(Rtr) != ytr).sum()),
                        test_err=int((c.predict(Rte) != yte).sum()), literals=int(c.tree_.node_count - c.tree_.n_leaves),
                        secs=time.time() - t0))
    for r in out:
        r["train_acc"] = 1 - r["train_err"] / len(ytr)
        r["test_acc"] = 1 - r["test_err"] / len(yte)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--out", default="results/x8")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--cache-raw", action="store_true", help="fetch and cache the raw numeric sets, then exit")
    ap.add_argument("--equal-time", action="store_true", help="F4: every method gets the gradient variant's time")
    a = ap.parse_args()
    global EQUAL
    EQUAL = a.equal_time
    J = jobs()
    if a.cache_raw:
        for d in NUMERIC:
            Xr, y = load_raw(d)
            print(d, Xr.shape, flush=True)
        return
    if a.list:
        print(len(J))
        return
    torch.set_num_threads(1)
    os.makedirs(os.path.join(a.out, "jobs"), exist_ok=True)
    for i in (a.index if a.index is not None else range(len(J))):
        j = J[i]
        out = os.path.join(a.out, "jobs", f"{i}.json")
        if os.path.exists(out):
            continue
        tmp = tempfile.mkdtemp(prefix="x8_")
        t0 = time.time()
        try:
            if j["part"] == "thresh":
                Xr, y = load_raw(j["dataset"])
                folds = D.stratified_folds(y, 10, D.CV_SEED)
                rows = part_thresh(j, Xr, y, folds, tmp)
                n = len(y)
            else:
                X, y = D.load_dat(os.path.join("data/cp4im", j["dataset"] + ".dat"))
                folds = D.stratified_folds(y, 10, D.CV_SEED)
                Xtr, ytr, Xte, yte = D.train_test(X, y, folds, j["fold"])
                rows = (part_cnf if j["part"] == "cnf" else part_score)(j, X, y, Xtr, ytr, Xte, yte, tmp)
                n = len(y)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        res = dict(j, job=i, n=int(n), rows=rows, wall_s=time.time() - t0, host=os.uname().nodename)
        with open(out + ".tmp", "w") as f:
            json.dump(res, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        os.replace(out + ".tmp", out)
        print(i, j, [(r["method"], round(r["test_acc"], 3)) for r in rows], flush=True)


if __name__ == "__main__":
    main()
