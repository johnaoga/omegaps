#!/usr/bin/env python3
"""Write results/grb_queue/tasks.txt: every Gurobi solve of E7, E2, E8, E3 and the follow-up bounds, in that order.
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
# Follow-up: local optimality certificates (Hamming radius 5 and 20 around the E3 gradient model,
# 5 min each) for every circuit, and the decomposition lower bound imposed on a warm-started MIP
# (blocks of 40 rows, 30 s per block, then 5 min) for the 10 datasets with at most 1000 rows.
SMALL = set("audi aust hecl hepa lymp prtu soyb ttt vote zoo".split())
for mode in ("cert", "lbdec"):
    for ds in DS:
        if mode == "lbdec" and ds not in SMALL:
            continue
        for task, soft in CIRC:
            tag = f"{ds}_{task}{'_soft' if soft else ''}"
            kk = "--depth 2" if task == "pdt" else "--k 5"
            extra = "--radii 5,20" if mode == "cert" else "--block 40 --block-time 30"
            lines.append((f"{mode}_{tag}", f"mkdir -p results/grb_bounds && python relax/grb_bounds.py {mode} "
                          f"--data data/cp4im/{ds}.dat --task {task} {kk} {soft} --warm results/e3/{tag}/model.json "
                          f"{extra} --time-limit 300 --tag {tag} --out results/grb_bounds/{mode}.jsonl"))
os.makedirs("results/grb_queue", exist_ok=True)
with open("results/grb_queue/tasks.txt", "w") as f:
    for tid, cmd in lines:
        f.write(f"{tid}\t{cmd}\n")
print(len(lines), "tasks")
