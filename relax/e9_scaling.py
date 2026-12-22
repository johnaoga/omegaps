#!/usr/bin/env python3
"""E9: scaling of the gradient backend against omegaps greedy, HiGHS MIP and Gurobi.

Synthetic data: m independent fair-coin items; target = OR of 5 planted conjunctions of 3 items,
labels flipped with probability 0.05. Three axes (the others fixed):
  N in {1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6}   (m = 50,  k = 5)
  m in {25, 50, 100, 200, 400, 800}           (N = 1e4, k = 5)
  k in {2, 5, 10, 20, 40}                     (N = 1e4, m = 100)
One call = one (axis point, task, seed). Gradient: exact relaxation, 1000 epochs, T1, polish.
Solvers run on the same .dat file (Gurobi only with --gurobi); MIPs get --mip-time seconds and are skipped above --mip-max-n.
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

from run_relax import run_one  # noqa: E402

POINTS = ([("N", n, 50, 5) for n in (1000, 3000, 10000, 30000, 100000, 300000, 1000000)]
          + [("m", 10000, m, 5) for m in (25, 50, 100, 200, 400, 800)]
          + [("k", 10000, 100, k) for k in (2, 5, 10, 20, 40)])


def make(N, m, seed, terms=5, size=3, noise=0.05):
    rng = np.random.default_rng(seed)
    X = (rng.random((N, m)) < 0.5).astype(np.uint8)
    T = [rng.choice(m, size=size, replace=False) for _ in range(terms)]
    y = np.zeros(N, dtype=np.uint8)
    for t in T:
        y |= X[:, t].all(1).astype(np.uint8)
    y ^= (rng.random(N) < noise).astype(np.uint8)
    return X, y, [t.tolist() for t in T]


def write_dat(path, X, y):
    with open(path, "w") as f:
        rows = np.concatenate([X, y[:, None]], 1)
        np.savetxt(f, rows, fmt="%d", delimiter=" ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, required=True, help="0 .. 6*len(POINTS)-1: point x task x seed")
    ap.add_argument("--omegaps", default="target/release/omegaps")
    ap.add_argument("--workdir", default="results/e9")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--mip-time", type=float, default=600)
    ap.add_argument("--mip-max-n", type=int, default=100000)
    ap.add_argument("--greedy-time", type=float, default=3600)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--gurobi", action="store_true", help="also run Gurobi (license: ~2 sessions)")
    ap.add_argument("--mip-only", action="store_true", help="skip gradient and greedy (rerun of the MIP part)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    combos = [(p, task, seed) for p in POINTS for task in ("cl", "rl") for seed in range(3)]
    if a.list:
        print(len(combos))
        return
    (axis, N, m, k), task, seed = combos[a.index]
    torch.set_num_threads(1)
    os.makedirs(os.path.join(a.workdir, "data"), exist_ok=True)
    tag = f"{axis}_N{N}_m{m}_k{k}_{task}_s{seed}"
    out = os.path.join(a.workdir, f"{tag}.jsonl")
    X, y, planted = make(N, m, seed)
    base = dict(axis=axis, N=N, m=m, k=k, task=task, seed=seed, planted=planted,
                planted_error=None)
    # error of the planted model (k >= 5 can represent it exactly for cl)
    yp = np.zeros(N, dtype=np.uint8)
    for t in planted:
        yp |= X[:, t].all(1).astype(np.uint8)
    base["planted_error"] = int((yp != y).sum())

    def emit(**kw):
        row = dict(base, **kw)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k_: row.get(k_) for k_ in ("axis", "N", "m", "k", "task", "method", "error", "secs")}),
              flush=True)

    if a.mip_only:
        dat = os.path.join(a.workdir, "data", f"N{N}_m{m}_s{seed}.dat")
        if not os.path.exists(dat):
            write_dat(dat + ".tmp", X, y)
            os.replace(dat + ".tmp", dat)
        mip_part(a, task, k, tag, dat, emit)
        return
    # gradient
    t0 = time.time()
    res, *_ = run_one(X, y, task, k=k, method="exact", seed=seed, epochs=a.epochs, lr=0.1, param="logit",
                      init="prototype", item_scale=0.3, threads=1)
    emit(method="grad-exact", error=int(round(res["polished_loss"] * N)), t1_error=int(round(res["t1_round_loss"] * N)),
         fit_s=res["fit_s"], round_s=res["round_s"], polish_s=res["polish_s"], epochs_run=res["epochs_run"],
         s_per_epoch=res["fit_s"] / max(1, res["epochs_run"]), secs=time.time() - t0)

    dat = os.path.join(a.workdir, "data", f"N{N}_m{m}_s{seed}.dat")
    if not os.path.exists(dat):
        write_dat(dat + ".tmp", X, y)
        os.replace(dat + ".tmp", dat)
    # omegaps greedy
    js = os.path.join(a.workdir, f"{tag}_greedy.json")
    t0 = time.time()
    subprocess.run([a.omegaps, "run", task, "--data", dat, "--k", str(k), "--solver", "greedy",
                    "--time-limit", str(a.greedy_time), "--output", js], check=False,
                   stdout=subprocess.DEVNULL)
    if os.path.exists(js):
        r = json.load(open(js))
        emit(method="omegaps-greedy", error=r["error"], secs=time.time() - t0, timed_out=r["timed_out"])
    if N <= a.mip_max_n:
        mip_part(a, task, k, tag, dat, emit)


def mip_part(a, task, k, tag, dat, emit):
    if True:
        js = os.path.join(a.workdir, f"{tag}_highs.json")
        t0 = time.time()
        subprocess.run([a.omegaps, "run", task, "--data", dat, "--k", str(k), "--solver", "mip",
                        "--time-limit", str(a.mip_time), "--threads", str(a.threads), "--output", js],
                       check=False, stdout=subprocess.DEVNULL)
        if os.path.exists(js):
            r = json.load(open(js))
            emit(method="omegaps-highs", error=r["error"], secs=time.time() - t0, mip_gap=r["mip_gap"],
                 proved_optimal=r["proved_optimal"])
        if not a.gurobi:
            return
        js = os.path.join(a.workdir, f"{tag}_grb.json")
        t0 = time.time()
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_grb.py"),
                        "--data", dat, "--task", task, "--k", str(k), "--time-limit", str(a.mip_time),
                        "--threads", str(a.threads), "--out", js], check=False, stdout=subprocess.DEVNULL)
        if os.path.exists(js):
            r = json.load(open(js))
            emit(method="gurobi", error=(int(round(r["obj"])) if r.get("obj") is not None else None),
                 secs=time.time() - t0, bound=r.get("bound"), gap=r.get("gap"), status=r.get("status"))


if __name__ == "__main__":
    main()
