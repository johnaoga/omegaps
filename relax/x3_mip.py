#!/usr/bin/env python3
"""X3: a fair MIP comparison. MIP solvers start from the greedy model; constant and greedy
columns; Gurobi on the E9 scaling data; CPU time next to wall time.

Part A, the 65 circuits (13 CP4IM sets x cl, rl, pdt, cl-alpha, rl-alpha; k = 5, pdt depth 2):
  constant : predict the majority class (errors = minority count)
  greedy   : omegaps greedy (Rust)
  highs_w  : HiGHS (omegaps --solver mip), warm-started from the greedy model, 1 h, 4 threads (as E2)
  grb_w    : Gurobi warm-started from the greedy model, 20 min, 16 threads (as E2), via the queue
Part B, the E9 N axis (m = 50, planted 5-term DNF, 5 % noise; N = 1e3 .. 1e6; cl, rl; seeds 0-2):
  greedy (1 h limit), HiGHS warm from greedy (600 s, 1 thread, N <= 1e5 as in E9),
  Gurobi cold and warm from greedy (600 s, 1 thread, every N; model building counts).
Every MIP run reports wall and CPU seconds.

  python relax/x3_mip.py greedy --index i --out results/x3 # optional: the greedy runs as an array (107)
  python relax/x3_mip.py prep  --out results/x3            # constant + greedy (A and B), Gurobi task lines
  python relax/x3_mip.py highs --index i --out results/x3  # i < 65: part A; 65.. : part B
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from e9_scaling import make  # noqa: E402
from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import export as EX  # noqa: E402
from omegaps_relax import ls as LS  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402

CP4IM = ["audi", "aust", "hecl", "hepa", "krkp", "lymp", "mush", "prtu", "soyb", "spli", "ttt", "vote", "zoo"]
CIRCUITS = [("cl", False), ("rl", False), ("pdt", False), ("cl", True), ("rl", True)]
E9_N = (1000, 3000, 10000, 30000, 100000, 300000, 1000000)
OMEGAPS = os.path.join(LS.ROOT, "target", "release", "omegaps")


def part_a():
    return [dict(part="A", dataset=ds, task=t, soft=s, k=3 if t == "pdt" else 5,
                 tag=f"{ds}_{t}{'_soft' if s else ''}", data=f"data/cp4im/{ds}.dat")
            for ds in CP4IM for (t, s) in CIRCUITS]


def part_b(out="results/x3"):
    return [dict(part="B", dataset=f"e9_N{N}_s{seed}", N=N, task=t, soft=False, k=5, seed=seed,
                 tag=f"e9_N{N}_{t}_s{seed}", data=f"{out}/data/e9_N{N}_s{seed}.ombp")
            for N in E9_N for t in ("cl", "rl") for seed in range(3)]


def spec_of(c, m):
    return T.Spec(c["task"], m, k=c["k"] if c["task"] != "pdt" else 5, depth=2 if c["task"] == "pdt" else None,
                  soft=c["soft"])


def run_child(cmd, timeout=None):
    """Run a command; return (wall s, CPU s of the child and its threads)."""
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=timeout)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.time() - t0, (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)


def greedy(c, out, time_limit):
    js = os.path.join(out, "greedy", c["tag"] + ".json")
    if not os.path.exists(js):
        os.makedirs(os.path.dirname(js), exist_ok=True)
        cmd = [OMEGAPS, "run", c["task"], "--data", c["data"], "--k", str(c["k"]), "--solver", "greedy",
               "--time-limit", str(time_limit), "--output", js + ".tmp"]
        if c["soft"]:
            cmd.append("--soft")
        wall, cpu = run_child(cmd)
        g = json.load(open(js + ".tmp"))
        g.update(wall_s=wall, cpu_s=cpu)
        json.dump(g, open(js, "w"))
        os.remove(js + ".tmp")
    return js


def greedy_one(a):
    """One greedy run (data generated if needed): lets prep run as an array before assembling."""
    C = part_a() + part_b(a.out)
    if a.list:
        print(len(C))
        return
    c = C[a.index]
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True)
    if c["part"] == "B" and not os.path.exists(c["data"]):
        X, y, _ = make(c["N"], 50, c["seed"])
        LS.write_ombp(c["data"], X, y)
    print(c["tag"], greedy(c, a.out, 3600), flush=True)


def prep(a):
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True)
    rows, tasks = [], []
    for c in part_a() + part_b(a.out):
        if c["part"] == "B" and not os.path.exists(c["data"]):
            X, y, _ = make(c["N"], 50, c["seed"])
            LS.write_ombp(c["data"], X, y)
        X, y = D.load_dat(c["data"])
        spec = spec_of(c, X.shape[1])
        js = greedy(c, a.out, 3600)
        g = json.load(open(js))
        w = EX.from_on_params(spec, g["on_params"])
        loss = T.discrete_loss(spec, w, X, y)
        assert int(loss) == g["error"], (c["tag"], loss, g["error"])
        mp = os.path.join(a.out, "greedy", c["tag"] + ".model.json")
        json.dump({k_: v.tolist() for k_, v in w.items()}, open(mp, "w"))
        rows.append(dict(c, n=int(len(y)), constant=int(min(y.sum(), len(y) - y.sum())), greedy=g["error"],
                         greedy_s=g["wall_s"], greedy_timed_out=g["timed_out"]))
        soft = " --soft" if c["soft"] else ""
        kk = f"--k {c['k']}" if c["task"] != "pdt" else "--k 5 --depth 2"
        if c["part"] == "A":
            tasks.append((f"x3_{c['tag']}_w", f"mkdir -p {a.out}/grb && python relax/run_grb.py --data {c['data']} "
                          f"--task {c['task']} {kk}{soft} --time-limit 1200 --threads $GRB_THREADS "
                          f"--warm-start {mp} --log {a.out}/grb/{c['tag']}_w.grb.log --out {a.out}/grb/{c['tag']}_w.json"))
        else:
            for mode in ("c", "w"):
                ws = f" --warm-start {mp}" if mode == "w" else ""
                tasks.append((f"x3_{c['tag']}_{mode}", f"mkdir -p {a.out}/grb && timeout 7200 python relax/run_grb.py "
                              f"--data {c['data']} --task {c['task']} {kk} --time-limit 600 --threads 1{ws} "
                              f"--log {a.out}/grb/{c['tag']}_{mode}.grb.log --out {a.out}/grb/{c['tag']}_{mode}.json"))
        print(c["tag"], rows[-1]["constant"], rows[-1]["greedy"], flush=True)
    with open(os.path.join(a.out, "baselines.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "grb_tasks.txt"), "w") as f:
        for tid, cmd in tasks:
            f.write(f"{tid}\t{cmd}\n")
    print(len(rows), "baselines;", len(tasks), "Gurobi tasks")


def highs(a):
    C = part_a() + [c for c in part_b(a.out) if c["N"] <= 100000]
    if a.list:
        print(len(C))
        return
    c = C[a.index]
    js = os.path.join(a.out, "highs", c["tag"] + "_w.json")
    if os.path.exists(js):
        return
    os.makedirs(os.path.dirname(js), exist_ok=True)
    g = os.path.join(a.out, "greedy", c["tag"] + ".json")
    tl, th = (3600, 4) if c["part"] == "A" else (600, 1)
    cmd = [OMEGAPS, "run", c["task"], "--data", c["data"], "--k", str(c["k"]), "--solver", "mip",
           "--time-limit", str(tl), "--threads", str(th), "--warm-start", g,
           "--mip-log", js[:-5] + ".highs.log", "--output", js + ".tmp"]
    if c["soft"]:
        cmd.append("--soft")
    wall, cpu = run_child(cmd)
    r = json.load(open(js + ".tmp"))
    r.update(wall_s=wall, cpu_s=cpu, time_limit=tl, threads=th, warm="greedy", tag=c["tag"], part=c["part"])
    json.dump(r, open(js, "w"))
    os.remove(js + ".tmp")
    print(c["tag"], r["error"], f"wall {wall:.0f}s cpu {cpu:.0f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["greedy", "prep", "highs"])
    ap.add_argument("--index", type=int)
    ap.add_argument("--out", default="results/x3")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    {"greedy": greedy_one, "prep": prep, "highs": highs}[a.mode](a)


if __name__ == "__main__":
    main()
