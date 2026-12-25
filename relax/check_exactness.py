#!/usr/bin/env python3
"""E0 smoke test: closed forms equal brute-force expectations; T1 rounding never raises F."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from omegaps_relax import tasks as T  # noqa: E402
from omegaps_relax import train as TR  # noqa: E402

CASES = [("cl", dict(m=3, k=2)), ("rl", dict(m=3, k=2)), ("pdt", dict(m=2, depth=2)),
         ("cc", dict(m=3, k=3)), ("bmf", dict(m=3, k=2, n_rows=2)),
         ("cl", dict(m=3, k=2, soft=True, M=3)), ("rl", dict(m=2, k=2, soft=True, M=2))]

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    worst = 0.0
    cases = [(t, kw, "auto") for t, kw in CASES]
    cases += [(t, kw, "dft") for t, kw in CASES if kw.get("soft")]  # both Poisson-binomial paths
    for task, kw, pb in cases:
        T.PB_METHOD = pb
        spec = T.Spec(task, **kw)
        for _ in range(5):
            N = 6 if task != "bmf" else kw["n_rows"]
            X = rng.integers(0, 2, size=(N, kw["m"])).astype(np.uint8)
            y = rng.integers(0, 2, size=N).astype(np.uint8)
            th = {k_: torch.as_tensor(rng.normal(size=s) if k_ == "alpha" else rng.uniform(size=s))
                  for k_, s in spec.shapes().items()}
            F = T.expected_loss(spec, th, torch.as_tensor(X, dtype=torch.float64),
                                torch.as_tensor(y, dtype=torch.float64)).item()
            worst = max(worst, abs(F - T.brute_force_expectation(spec, th, X, y)))
            w, f0, f1 = TR.round_t1(spec, th, X, y)  # asserts monotonicity internally
            assert abs(T.discrete_loss(spec, w, X, y) - f1) < 1e-9
    print(f"max |closed form - brute force| = {worst:.2e}")
    assert worst < 1e-10
    print("E0 OK")
