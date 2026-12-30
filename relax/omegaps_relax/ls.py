"""Python bridge to the Rust local search (`target/release/omegaps-ls`, src/solvers/local_search.rs).

write_ombp : fast packed data file (b"OMBP", u64 n, u64 m, then n rows of m+1 bytes, label last)
run_ls     : run omegaps-ls on a data file from a start ("random", "prototype" or a model dict)
             and return its JSON report, with the best model as numpy arrays in report["w"].
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIN = os.environ.get("OMEGAPS_LS", os.path.join(ROOT, "target", "release", "omegaps-ls"))


def write_ombp(path, X, y):
    X = np.ascontiguousarray(X, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8)
    n, m = X.shape
    buf = np.empty((n, m + 1), dtype=np.uint8)
    buf[:, :m] = X
    buf[:, m] = y
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"OMBP")
        f.write(np.array([n, m], dtype="<u8").tobytes())
        buf.tofile(f)
    os.replace(tmp, path)


def model_json(w):
    return {k: np.asarray(v).astype(int).tolist() for k, v in w.items()}


def run_ls(data, task, k=5, depth=2, soft=False, moves="full", start="random", budget=60.0, seed=0,
           target=None, lam=0.0, max_items=None, descent_only=False, noise=0.25, test_data=(), gate_kick=False, rk_noise=None, kick_size=1, restart_after=None, extra_args=(),
           binary=BIN, timeout_pad=120.0):
    """Run omegaps-ls. `start` is "random", "prototype" or a model dict {"A", "S"/"L", "alpha"}."""
    tmpdir = tempfile.mkdtemp(prefix="ls_")
    try:
        if isinstance(start, dict):
            sp = os.path.join(tmpdir, "start.json")
            with open(sp, "w") as f:
                json.dump(model_json(start), f)
            start_arg = sp
        else:
            start_arg = start
        out = os.path.join(tmpdir, "out.json")
        cmd = [binary, "--data", str(data), "--task", task, "--k", str(k), "--depth", str(depth),
               "--moves", moves, "--start", start_arg, "--budget", str(budget), "--seed", str(seed),
               "--lam", str(lam), "--noise", str(noise), "--out", out]
        if soft:
            cmd.append("--soft")
        if target is not None:
            cmd += ["--target", str(target)]
        if max_items is not None:
            cmd += ["--max-items", str(max_items)]
        if descent_only:
            cmd.append("--descent-only")
        if gate_kick:
            cmd.append("--gate-kick")
        cmd += list(extra_args)
        if kick_size != 1:
            cmd += ["--kick-size", str(kick_size)]
        if restart_after is not None:
            cmd += ["--restart-after", str(restart_after)]
        if rk_noise is not None:  # (pg1, pg2, ps)
            cmd += ["--pg1", str(rk_noise[0]), "--pg2", str(rk_noise[1]), "--ps", str(rk_noise[2])]
        for p in test_data:
            cmd += ["--test-data", str(p)]
        subprocess.run(cmd, check=True, timeout=budget + timeout_pad)
        with open(out) as f:
            r = json.load(f)
    finally:
        for fn in os.listdir(tmpdir):
            os.remove(os.path.join(tmpdir, fn))
        os.rmdir(tmpdir)
    mo = r.get("model")
    if mo is not None:
        w = {"A": np.array(mo["A"], dtype=np.int64)}
        for key in ("S", "L", "alpha"):
            if key in mo:
                w[key] = np.array(mo[key], dtype=np.int64)
        r["w"] = w
    return r
