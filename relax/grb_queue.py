#!/usr/bin/env python3
"""A file-based task queue for Gurobi solves (the WLS academic license allows ~2 sessions).

  python relax/grb_queue.py --tasks results/grb_queue/tasks.txt --state results/grb_queue

tasks.txt: one task per line, "<id>\t<shell command>". A worker claims a task by creating
<state>/claim/<id> (atomic mkdir), runs it with GRB_ALLOWED=1 and writes <state>/done/<id>.json.
Run exactly as many workers as the license allows. A claim older than --stale-hours without a
done marker (its worker was killed) is taken over. The worker stops starting new tasks when
less than --min-remaining seconds of its Slurm allocation are left.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time


def slurm_end():
    """Epoch time at which this Slurm job will be killed (None outside Slurm)."""
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%e"], capture_output=True, text=True).stdout.strip()
        return time.mktime(time.strptime(out, "%Y-%m-%dT%H:%M:%S"))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--min-remaining", type=float, default=2700)
    ap.add_argument("--stale-hours", type=float, default=3.0)
    a = ap.parse_args()
    claim, done = os.path.join(a.state, "claim"), os.path.join(a.state, "done")
    os.makedirs(claim, exist_ok=True)
    os.makedirs(done, exist_ok=True)
    end = slurm_end()
    env = dict(os.environ, GRB_ALLOWED="1")
    while True:
        tasks = [ln.rstrip("\n").split("\t", 1) for ln in open(a.tasks) if ln.strip() and not ln.startswith("#")]
        started = False
        for tid, cmd in tasks:
            if os.path.exists(os.path.join(done, tid + ".json")):
                continue
            if end and end - time.time() < a.min_remaining:
                print("not enough time left; exiting", flush=True)
                return
            c = os.path.join(claim, tid)
            try:
                os.mkdir(c)
            except FileExistsError:
                if time.time() - os.path.getmtime(c) < a.stale_hours * 3600:
                    continue
                shutil.rmtree(c, ignore_errors=True)
                try:
                    os.mkdir(c)
                except FileExistsError:
                    continue
            with open(os.path.join(c, "who"), "w") as f:
                f.write(f"{os.environ.get('SLURM_JOB_ID')} {time.ctime()}\n")
            t0 = time.time()
            print(f"[{time.ctime()}] start {tid}: {cmd}", flush=True)
            rc = subprocess.run(["bash", "-c", cmd], env=env).returncode
            with open(os.path.join(done, tid + ".json"), "w") as f:
                json.dump(dict(id=tid, rc=rc, secs=time.time() - t0, cmd=cmd,
                               worker=os.environ.get("SLURM_JOB_ID")), f)
            print(f"[{time.ctime()}] done {tid} rc={rc} {time.time() - t0:.0f}s", flush=True)
            started = True
            break  # re-read the task list (it may have been extended)
        if not started:
            print("queue empty", flush=True)
            return


if __name__ == "__main__":
    main()
