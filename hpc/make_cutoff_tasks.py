#!/usr/bin/env python3
"""Append Gurobi cutoff tasks to results/grb_queue/tasks.txt (the queue re-reads it after each task).

For every circuit on the 10 datasets with at most 1000 rows whose best known training error is > 0
and not yet proved optimal, run a cold Gurobi MIP with Cutoff = best - 1 for 20 min
(relax/grb_bounds.py cutoff). "Infeasible" proves the best known model optimal; a solution is a
better model; a time-out leaves the question open. The best known error is the minimum over E2
(gradient, HiGHS, Gurobi) and E13 (polish+, ILS from gradient and random starts), read from the
E13 summary table.

usage: python hpc/make_cutoff_tasks.py reports/summary/e13_ils.csv
"""
import csv
import math
import os
import sys

SMALL = set("audi aust hecl hepa lymp prtu soyb ttt vote zoo".split())
COLS = ["grad_polished", "grad_plus", "grad_ils", "random_ils", "grad_e2", "highs", "gurobi"]
rows = list(csv.DictReader(open(sys.argv[1])))
path = "results/grb_queue/tasks.txt"
have = {l.split("\t")[0] for l in open(path)} if os.path.exists(path) else set()
new = []
for r in rows:
    tag = r["tag"]
    ds, rest = tag.split("_", 1)
    if ds not in SMALL or r.get("gurobi_opt") == "True":
        continue
    vals = [float(r[c]) for c in COLS if r.get(c) not in (None, "", "nan")]
    best = min(v for v in vals if not math.isnan(v))
    if best <= 0:
        continue
    soft = "--soft" if rest.endswith("_soft") else ""
    task = rest.replace("_soft", "")
    kk = "--depth 2" if task == "pdt" else "--k 5"
    tid = f"cutoff_{tag}"
    if tid in have:
        continue
    new.append(f"{tid}\tmkdir -p results/grb_bounds && python relax/grb_bounds.py cutoff --data data/cp4im/{ds}.dat "
               f"--task {task} {kk} {soft} --best {best:g} --time-limit 1200 --tag {tag} "
               f"--out results/grb_bounds/cutoff.jsonl\n")
with open(path, "a") as f:
    f.writelines(new)
print(len(new), "cutoff tasks appended")
