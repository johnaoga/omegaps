#!/usr/bin/env python3
"""Write results/grb_queue/tasks.txt: every Gurobi solve of E7, E2, E8 and E3, in that order.
Time limits are shorter than the first plan (license: 2 sessions), threads = $GRB_THREADS."""
import os

DS = "audi aust hecl hepa krkp lymp mush prtu soyb spli ttt vote zoo".split()
CIRC = [("cl", ""), ("rl", ""), ("pdt", ""), ("cl", "--soft"), ("rl", "--soft")]
T = "--threads $GRB_THREADS"
lines = []
for ds in DS:                                     # E7: min-size clustering, 15 min
    for k in (2, 3, 5):
        for fr in ("0.05", "0.1"):
            tag = f"{ds}_k{k}_min{fr}"
            lines.append((f"e7_{tag}", f"mkdir -p results/e7 && python relax/run_grb.py --data data/cp4im/{ds}.dat "
                          f"--task cc --k {k} --min-frac {fr} --time-limit 900 {T} --log results/e7/{tag}.grb.log "
                          f"--out results/e7/{tag}_grb.json"))
for ds in DS:                                     # E7b: descriptive objective, min size 10%, 15 min
    for k in (2, 3, 5):
        tag = f"{ds}_k{k}_min0.1_desc"
        lines.append((f"e7d_{tag}", f"mkdir -p results/e7 && python relax/run_grb.py --data data/cp4im/{ds}.dat "
                      f"--task cc --k {k} --min-frac 0.1 --desc --time-limit 900 {T} --log results/e7/{tag}.grb.log "
                      f"--out results/e7/{tag}_grb.json"))
for ds in DS:                                     # E2: cold Gurobi, 20 min
    for task, soft in CIRC:
        tag = f"{ds}_{task}{'_soft' if soft else ''}"
        k = "--depth 2" if task == "pdt" else "--k 5"
        lines.append((f"e2_{tag}", f"mkdir -p results/e2_grb && python relax/run_grb.py --data data/cp4im/{ds}.dat "
                      f"--task {task} {k} {soft} --time-limit 1200 {T} --log results/e2_grb/{tag}.grb.log "
                      f"--out results/e2_grb/{tag}.json --model-out results/e2_grb/{tag}.model.json"))
for ds in DS:                                     # E8: BMF warm-started from the best gradient/ASSO model, 15 min
    for k in (2, 5, 10):
        lines.append((f"e8_{ds}_k{k}", f"bash hpc/e8_grb_task.sh {ds} {k} 900"))
for i in range(65):                               # E3: gradient model as MIP start, 10 min (compared with cold E2 at 10 min)
    lines.append((f"e3_{i}", f"bash hpc/e3_grb_task.sh {i} 600"))
os.makedirs("results/grb_queue", exist_ok=True)
with open("results/grb_queue/tasks.txt", "w") as f:
    for tid, cmd in lines:
        f.write(f"{tid}\t{cmd}\n")
print(len(lines), "tasks")
