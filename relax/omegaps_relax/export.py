"""Map a discrete model to omegaps Param NodeIds (``on_params``) and back-check it.

The NodeId layout follows omegaps' builders (src/dsl/builder.rs, src/problems/*):
inputs first, then per pattern its item params (and, for soft patterns, its unary
threshold params) followed by the pattern node, then the task-specific top layer.
"""
from __future__ import annotations

import json
import subprocess

import numpy as np


def pattern_param_ids(spec):
    """(item_ids k x m, alpha_ids k x m or None, first NodeId after the pattern layer)."""
    m, k = spec.m, spec.k
    block = (2 * m + 1) if spec.soft else (m + 1)
    items = np.array([[m + t * block + j for j in range(m)] for t in range(k)])
    alpha = np.array([[m + t * block + m + j for j in range(m)] for t in range(k)]) if spec.soft else None
    return items, alpha, m + k * block


def on_params(spec, w):
    """Sorted Param NodeIds that are on in omegaps' encoding of model `w`."""
    on = []
    if spec.task == "bmf":
        n, m = spec.n_rows, spec.m
        block = n + 2 * m + 3
        for r in range(spec.k):
            base = (n + m) + r * block
            on += [base + t for t in range(n) if w["R"][r, t]]
            on += [base + n + i for i in range(m) if not w["C"][r, i]]  # col params pass through NOT
        return sorted(on)
    items, alpha, P = pattern_param_ids(spec)
    on += items[w["A"] == 1].tolist()
    if spec.soft:
        for t in range(spec.k):
            a = int(w["alpha"][t])
            if a > spec.m:
                raise ValueError("omegaps' unary threshold has at most m params")
            on += alpha[t, :a].tolist()
    k = spec.k
    if spec.task == "cl":
        on += [P + t for t in range(k) if w["S"][t]]
    elif spec.task == "rl":
        base = P + k + (k + 1)
        on += [base + r for r in range(k + 1) if w["L"][r]]
    elif spec.task == "pdt":
        nl = 1 << spec.depth
        base = P + k + nl
        on += [base + leaf for leaf in range(nl) if w["L"][leaf]]
    return sorted(int(x) for x in on)


def from_on_params(spec, on):
    """Inverse of on_params for cl / rl / pdt (itemsets or alpha-gates): the model dict."""
    on = set(int(x) for x in on)
    items, alpha_ids, P = pattern_param_ids(spec)
    k = spec.k
    w = {"A": np.array([[int(items[t, j]) in on for j in range(spec.m)] for t in range(k)], dtype=np.int64)}
    if spec.soft:
        w["alpha"] = np.array([sum(int(a) in on for a in alpha_ids[t]) for t in range(k)], dtype=np.int64)
    if spec.task == "cl":
        w["S"] = np.array([(P + t) in on for t in range(k)], dtype=np.int64)
    elif spec.task == "rl":
        base = P + k + (k + 1)
        w["L"] = np.array([(base + r) in on for r in range(k + 1)], dtype=np.int64)
    elif spec.task == "pdt":
        nl = 1 << spec.depth
        base = P + k + nl
        w["L"] = np.array([(base + leaf) in on for leaf in range(nl)], dtype=np.int64)
    else:
        raise ValueError(spec.task)
    return w


def write_model(path, spec, w, **meta):
    doc = {"on_params": on_params(spec, w), "task": spec.task, "k": spec.k, "soft": spec.soft}
    doc.update({k_: (v.tolist() if isinstance(v, np.ndarray) else v) for k_, v in meta.items()})
    with open(path, "w") as f:
        json.dump(doc, f)
    return doc


def omegaps_eval(binary, spec, data_path, model_path, labels=True):
    """Error of the model as computed by omegaps itself (`omegaps eval`)."""
    k_arg = spec.k
    cmd = [binary, "eval", spec.task, "--data", str(data_path), "--k", str(k_arg), "--params", str(model_path)]
    if spec.soft:
        cmd.append("--soft")
    if spec.task in ("cc", "bmf"):
        cmd.append("--labels" if labels else "--no-labels")
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])
