#!/usr/bin/env python3
"""X1: does the gradient buy anything at scale? Same code base, one core, equal time, 10 seeds.

Data (training error is the objective; real data also report test error)
  indep : E9 generator, m = 50 fair-coin items, planted 5-term DNF (3 items/term), 5 % noise,
          N in {1e3, 1e4, 1e5, 1e6}
  corr  : m = 100 correlated items (10 blocks, Gaussian copula rho = 0.6, marginals 0.2-0.6),
          planted 5-term DNF (4 items/term, drawn across blocks), 5 % noise, N in {1e4, 1e5, 1e6}
  real  : six OpenML datasets with 1e5-1e6 rows (relax/x1_data.py), 80/20 split, k in {5, 10}
Tasks: CL and RL, k = 5 (real: 5 and 10). Seed s: planted data are regenerated with seed s.

Methods (one job = one method on one configuration; budget B by training size:
60 s up to 1e3 rows, 120 s up to 1e4, 600 s up to 2e5, 1800 s above)
  grad_full : exact relaxation, full-batch Adam, 1000 epochs (lr 0.1, logits, prototype init 0.3,
              early stop after 60 epochs without progress) = the E9 pipeline; curve: error of the
              model rounded at 1/2 every 25 epochs (evaluation time not counted). Then round at
              1/2, 1-flip descent (Rust), and ILS with all moves for B more seconds (grad_full+ls).
  grad_mb   : the same relaxation with mini-batch Adam (batch 2048, lr 0.05) for B/2 seconds,
              then round, descend, ILS until B (grad_mb+ls)
  rand_ls   : random start, ILS with all moves (Rust) for B seconds
  sub2k     : ILS on 2,000 random training rows for min(B, 60) s; the model is scored on the full
              training data, then descended on it (all moves, one descent)
  greedy    : omegaps greedy (Rust), time limit B
Every job writes results/x1/jobs/<index>.json (collect with relax/analysis/x1_summary.py).

  python relax/x1_scale.py --list                      # number of jobs
  python relax/x1_scale.py --index 17 --out results/x1
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from e9_scaling import make as make_indep  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402

REAL = ["census", "diabetes", "covtype", "airlines", "poker", "higgs"]
METHODS = ["grad_full", "grad_mb", "rand_ls", "sub2k", "greedy"]


def configs():
    out = []
    for N in (1000, 10000, 100000, 1000000):
        for task in ("cl", "rl"):
            for seed in range(10):
                out.append(dict(family="indep", data=f"indep_N{N}", N=N, task=task, k=5, seed=seed))
    for N in (10000, 100000, 1000000):
        for task in ("cl", "rl"):
            for seed in range(10):
                out.append(dict(family="corr", data=f"corr_N{N}", N=N, task=task, k=5, seed=seed))
    for ds in REAL:
        for task in ("cl", "rl"):
            for k in (5, 10):
                for seed in range(10):
                    out.append(dict(family="real", data=ds, N=None, task=task, k=k, seed=seed))
    return out


def jobs():
    out = []
    for c in configs():
        for meth in METHODS:
            if meth == "greedy" and c["family"] == "real" and c["seed"] > 0:
                continue  # deterministic: one run per real dataset
            out.append(dict(c, method=meth))
    return out


def budget(n):
    return 60.0 if n <= 1000 else 120.0 if n <= 10000 else 600.0 if n <= 200000 else 1800.0


# ---------------------------------------------------------------------------- data
def make_corr(N, seed, m=100, terms=5, size=4, noise=0.05, blocks=10, rho=0.6):
    """Correlated items (Gaussian copula, one latent factor per block of m/blocks items),
    marginals U(0.2, 0.6); planted OR of `terms` conjunctions whose items span blocks."""
    from scipy.stats import norm
    rng = np.random.default_rng(10_000 + seed)
    p = rng.uniform(0.2, 0.6, size=m)
    thr = norm.ppf(1 - p).astype(np.float32)
    block = np.repeat(np.arange(blocks), m // blocks)
    # terms: resample until the positive rate is in [0.25, 0.6] on a pilot sample
    rng_t = np.random.default_rng(20_000 + seed)
    X = np.empty((N, m), dtype=np.uint8)
    ch = 200_000
    for s0 in range(0, N, ch):
        n = min(ch, N - s0)
        Z = rng.standard_normal((n, blocks), dtype=np.float32)
        E = rng.standard_normal((n, m), dtype=np.float32)
        V = np.sqrt(rho) * Z[:, block] + np.sqrt(1 - rho) * E
        X[s0:s0 + n] = V > thr
    for _ in range(1000):
        Tm = [np.sort(rng_t.choice(m, size=size, replace=False)) for _ in range(terms)]
        yy = np.zeros(min(N, 20000), dtype=np.uint8)
        for t in Tm:
            yy |= X[: len(yy), t].all(1)
        if 0.25 <= yy.mean() <= 0.6:
            break
    y = np.zeros(N, dtype=np.uint8)
    for t in Tm:
        y |= X[:, t].all(1).astype(np.uint8)
    y ^= (rng.random(N) < noise).astype(np.uint8)
    return X, y, [t.tolist() for t in Tm]


def get_data(c, root, workdir):
    """(train path, test path or None, X, y, planted or None)."""
    if c["family"] == "real":
        d = os.path.join(root, "data", "x1")
        tr, te = os.path.join(d, c["data"] + "_train.ombp"), os.path.join(d, c["data"] + "_test.ombp")
        X, y = read_ombp(tr)
        return tr, te, X, y, None
    N, s = c["N"], c["seed"]
    X, y, planted = make_indep(N, 50, s) if c["family"] == "indep" else make_corr(N, s)
    path = os.path.join(workdir, "data", f"{c['data']}_s{s}.ombp")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        LS.write_ombp(path + f".{os.getpid()}", X, y)
        os.replace(path + f".{os.getpid()}", path)
    return path, None, X, y, planted


def read_ombp(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"OMBP"
        n, m = np.frombuffer(f.read(16), dtype="<u8")
        buf = np.fromfile(f, dtype=np.uint8).reshape(int(n), int(m) + 1)
    return buf[:, :-1], buf[:, -1].copy()


def planted_error(X, y, planted):
    yp = np.zeros(len(y), dtype=np.uint8)
    for t in planted:
        yp |= X[:, t].all(1).astype(np.uint8)
    return int((yp != y).sum())


# ---------------------------------------------------------------------------- gradient
def round_half(th):
    return {k_: (v.detach().numpy() > 0.5).astype(np.int64) for k_, v in th.items()}


def disc_err(spec, w, X, y, chunk=200_000):
    e = 0
    for s0 in range(0, len(y), chunk):
        e += int(T.discrete_errors(spec, w, X[s0:s0 + chunk], y[s0:s0 + chunk]).sum())
    return e


def train(spec, X, y, seed, epochs=1000, lr=0.1, batch=None, time_limit=None, ckpt_epochs=25,
          ckpt_s=None, patience=60):
    """Adam on the exact relaxation (logit parameters, prototype init 0.3). Full batch when
    batch is None (one step per epoch, early stop as in train.fit), else mini-batches.
    Returns (theta, curve [(train seconds, errors at rounding 1/2)], epochs run, train seconds)."""
    torch.manual_seed(seed)
    th0 = spec.init(seed, item_scale=0.3, X=X, y=y, how="prototype")
    raw = {k_: torch.logit(v.clamp(1e-4, 1 - 1e-4)).requires_grad_(True) for k_, v in th0.items()}
    view = lambda: {k_: torch.sigmoid(v) for k_, v in raw.items()}  # noqa: E731
    opt = torch.optim.Adam(list(raw.values()), lr=lr)
    Xt = torch.as_tensor(X, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    n = len(y)
    rng = np.random.default_rng(seed)
    curve, clock, best, stall, ep = [], 0.0, float("inf"), 0, 0
    next_ck = ckpt_s
    for ep in range(1, epochs + 1):
        t0 = time.process_time()
        if batch is None:
            opt.zero_grad()
            F = T.expected_errors(spec, view(), Xt, yt).sum()
            (F / n).backward()
            opt.step()
            val = F.item()
        else:
            perm = torch.as_tensor(rng.permutation(n))
            for s0 in range(0, n, batch):
                idx = perm[s0:s0 + batch]
                opt.zero_grad()
                F = T.expected_errors(spec, view(), Xt[idx], yt[idx]).mean()
                F.backward()
                opt.step()
                if time_limit and clock + (time.process_time() - t0) > time_limit:
                    break
            val = None
        clock += time.process_time() - t0
        if (ckpt_s is None and ep % ckpt_epochs == 0) or (ckpt_s is not None and clock >= next_ck):
            curve.append((clock, disc_err(spec, round_half(view()), X, y)))
            if ckpt_s is not None:
                next_ck = clock + ckpt_s
        if val is not None:
            if val < best - 1e-7:
                best, stall = val, 0
            else:
                stall += 1
                if stall >= patience:
                    break
        if time_limit and clock > time_limit:
            break
    th = {k_: v.detach() for k_, v in view().items()}
    curve.append((clock, disc_err(spec, round_half(th), X, y)))
    return th, curve, ep, clock


# ---------------------------------------------------------------------------- methods
def run_job(j, root, workdir, omegaps):
    tr, te, X, y, planted = get_data(j, root, workdir)
    n, m = X.shape
    B = budget(n)
    spec = T.Spec(j["task"], m, k=j["k"])
    res = dict(j, n=int(n), m=int(m), budget=B, pos=int(y.sum()))
    if planted is not None:
        res.update(planted=planted, planted_error=planted_error(X, y, planted))
    test = [te] if te else []
    torch.set_num_threads(1)
    meth = j["method"]
    if meth in ("grad_full", "grad_mb"):
        if meth == "grad_full":
            th, curve, eps, secs = train(spec, X, y, j["seed"])
        else:
            th, curve, eps, secs = train(spec, X, y, j["seed"], epochs=10**6, lr=0.05, batch=2048,
                                         time_limit=B / 2, ckpt_s=B / 40)
        w = round_half(th)
        res.update(train_s=secs, epochs_run=eps, curve=curve, round_err=disc_err(spec, w, X, y))
        r1 = LS.run_ls(tr, j["task"], k=j["k"], moves="flips", start=w, budget=10 * B, seed=j["seed"],
                       descent_only=True, test_data=test)
        res.update(flip_err=r1["best_err"], flip_s=secs + r1["total_s"], flip_test=_test(r1))
        extra = B if meth == "grad_full" else max(B - res["flip_s"], 0.0)
        r2 = LS.run_ls(tr, j["task"], k=j["k"], moves="full", start=r1["w"], budget=extra, seed=j["seed"],
                       test_data=test)
        off = res["flip_s"]
        res.update(ls_err=r2["best_err"], ls_s=off + r2["total_s"], ls_test=_test(r2), ls_iters=r2["iters"],
                   ls_trace=[(off + s, e) for s, _, e in r2["trace"]], ls_lits=r2["literals"],
                   model=r2["model"]["items"])
    elif meth == "rand_ls":
        r = LS.run_ls(tr, j["task"], k=j["k"], moves="full", start="random", budget=B, seed=j["seed"],
                      test_data=test)
        res.update(start_err=r["start_err"], first_err=r["first_obj"], first_s=r["first_s"], ls_err=r["best_err"],
                   ls_best_s=r["best_s"], ls_s=r["total_s"], ls_test=_test(r), ls_iters=r["iters"],
                   ls_trace=[(s, e) for s, _, e in r["trace"]], ls_lits=r["literals"], model=r["model"]["items"])
    elif meth == "sub2k":
        rng = np.random.default_rng(1000 + j["seed"])
        idx = np.sort(rng.choice(n, size=min(2000, n), replace=False))
        sp = os.path.join(workdir, "tmp", f"sub_{j['data']}_{j['task']}_{j['k']}_{j['seed']}_{os.getpid()}.ombp")
        os.makedirs(os.path.dirname(sp), exist_ok=True)
        LS.write_ombp(sp, X[idx], y[idx])
        t0 = time.time()
        r = LS.run_ls(sp, j["task"], k=j["k"], moves="full", start="random", budget=min(B, 60.0),
                      seed=j["seed"], test_data=[tr] + test)
        os.remove(sp)
        res.update(sub_err=r["best_err"], sub_best_s=r["best_s"], sub_s=r["total_s"],
                   full_err=r["test"][0]["errors"], full_test=(r["test"][1]["errors"] if test else None))
        r2 = LS.run_ls(tr, j["task"], k=j["k"], moves="full", start=r["w"], budget=B, seed=j["seed"],
                       descent_only=True, test_data=test)
        res.update(polish_err=r2["best_err"], polish_s=r2["total_s"], polish_test=_test(r2),
                   total_s=time.time() - t0, model=r2["model"]["items"])
    elif meth == "greedy":
        js = os.path.join(workdir, "tmp", f"greedy_{j['data']}_{j['task']}_{j['k']}_{j['seed']}.json")
        os.makedirs(os.path.dirname(js), exist_ok=True)
        t0 = time.time()
        subprocess.run([omegaps, "run", j["task"], "--data", tr, "--k", str(j["k"]), "--solver", "greedy",
                        "--time-limit", str(B), "--output", js], check=True, stdout=subprocess.DEVNULL)
        g = json.load(open(js))
        res.update(greedy_err=g["error"], greedy_s=time.time() - t0, timed_out=g["timed_out"],
                   model=g["params"])
        if test:
            mp = js + ".model.json"
            json.dump({"on_params": g["on_params"]}, open(mp, "w"))
            out = subprocess.run([omegaps, "eval", j["task"], "--data", te, "--k", str(j["k"]), "--params", mp],
                                 capture_output=True, text=True, check=True).stdout
            res["greedy_test"] = json.loads(out.strip().splitlines()[-1])["error"]
    else:
        raise ValueError(meth)
    if te:
        with open(te, "rb") as f:
            f.read(4)
            res["n_test"] = int(np.frombuffer(f.read(8), dtype="<u8")[0])
    return res


def _test(r):
    return r["test"][0]["errors"] if r.get("test") else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, nargs="*")
    ap.add_argument("--root", default=LS.ROOT)
    ap.add_argument("--out", default="results/x1")
    ap.add_argument("--omegaps", default=os.path.join(LS.ROOT, "target", "release", "omegaps"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--select", help="comma list key=value filters, e.g. family=real,method=greedy")
    a = ap.parse_args()
    J = jobs()
    if a.list:
        print(len(J))
        return
    idx = a.index if a.index else range(len(J))
    if a.select:
        f = dict(kv.split("=") for kv in a.select.split(","))
        idx = [i for i in idx if all(str(J[i][k_]) == v for k_, v in f.items())]
    os.makedirs(os.path.join(a.out, "jobs"), exist_ok=True)
    for i in idx:
        j = J[i]
        out = os.path.join(a.out, "jobs", f"{i}.json")
        if os.path.exists(out):
            continue
        t0 = time.time()
        try:
            res = run_job(j, a.root, a.out, a.omegaps)
        except Exception as e:  # noqa: BLE001
            import traceback
            res = dict(j, error=repr(e), tb=traceback.format_exc()[-2000:])
        res.update(job=i, wall_s=time.time() - t0, host=os.uname().nodename)
        with open(out + ".tmp", "w") as f:
            f.write(json.dumps(res) + "\n")
        os.replace(out + ".tmp", out)
        print(json.dumps({k_: res.get(k_) for k_ in ("job", "data", "task", "k", "seed", "method", "ls_err",
                                                    "greedy_err", "polish_err", "planted_error", "wall_s",
                                                    "error")}), flush=True)


if __name__ == "__main__":
    main()
