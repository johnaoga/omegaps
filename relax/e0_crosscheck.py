#!/usr/bin/env python3
"""E0 part 2: the Python discrete evaluator agrees with `omegaps eval` on random models.

For every dataset and circuit (cl, rl, pdt, cl/rl with alpha-gates, cc, bmf on small sets),
draw random models of varying density, export them to omegaps Param NodeIds, and compare the
error computed by omegaps with tasks.discrete_errors. One JSON line per model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import export as EX  # noqa: E402
from omegaps_relax import tasks as T  # noqa: E402

CIRCUITS = [("cl", dict(k=5)), ("rl", dict(k=5)), ("pdt", dict(depth=2)), ("pdt", dict(depth=3)),
            ("cl", dict(k=3, soft=True)), ("rl", dict(k=3, soft=True)), ("cc", dict(k=3)), ("bmf", dict(k=3))]


def random_model(spec, rng, density):
    w = {}
    for key, shp in spec.shapes().items():
        if key == "alpha":
            w[key] = rng.integers(0, 4, size=shp[0])
        elif key == "A":
            w[key] = (rng.random(shp) < density).astype(np.int64)
        else:
            w[key] = (rng.random(shp) < 0.5).astype(np.int64)
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--omegaps", default="target/release/omegaps")
    ap.add_argument("--data-dir", default="data/cp4im")
    ap.add_argument("--datasets", default="zoo,hepa,lymp,vote,audi,prtu,aust,ttt")
    ap.add_argument("--per-circuit", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    n_ok = n_all = 0
    for ds in a.datasets.split(","):
        path = os.path.join(a.data_dir, f"{ds}.dat")
        X, y = D.load_dat(path)
        for task, kw in CIRCUITS:
            if task == "bmf" and X.shape[0] * X.shape[1] > 20000:
                continue
            spec = T.Spec(task, X.shape[1], n_rows=X.shape[0] if task == "bmf" else None, **kw)
            yy = None if task in ("cc", "bmf") else y
            for i in range(a.per_circuit):
                density = [0.01, 0.03, 0.08, 0.2, 0.5, 0.0][i % 6]
                w = random_model(spec, rng, density)
                if spec.soft:
                    w["alpha"] = np.minimum(w["alpha"], spec.m)
                py = int(T.discrete_errors(spec, w, X, yy).sum())
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                    tmp = f.name
                EX.write_model(tmp, spec, w)
                try:
                    om = EX.omegaps_eval(a.omegaps, spec, path, tmp)["error"]
                    err = None
                except Exception as e:  # noqa: BLE001
                    om, err = None, repr(e)[:300]
                os.unlink(tmp)
                ok = om == py
                n_all += 1
                n_ok += ok
                row = dict(dataset=ds, task=task, soft=spec.soft, k=spec.k, depth=spec.depth,
                           density=density, python_error=py, omegaps_error=om, match=ok, error=err)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
    print(f"{n_ok} of {n_all} models match omegaps")
    if n_ok != n_all:  # fail closed (audit A1)
        sys.exit(1)


if __name__ == "__main__":
    main()
