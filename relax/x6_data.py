#!/usr/bin/env python3
"""X6 data: more binary classification datasets (OpenML), binarised like CP4IM, as .dat files.

Same binarisation as relax/x1_data.py (one item per nominal value or small-domain value with
support >= 1 %, one item per quintile interval of a numeric feature). Datasets that overlap the
13 CP4IM ones (e.g. credit-approval = australian) are left out. Output: data/x6/<name>.dat and
data/x6/<name>.json (source, target, item names).

  python relax/x6_data.py --out data/x6
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from sklearn.datasets import fetch_openml  # noqa: E402

from x1_data import binarise  # noqa: E402

# name: (OpenML name, version, positive class as a string, or a callable on the target strings)
DATASETS = {
    "credit-g": ("credit-g", 1, "bad"),
    "pima": ("diabetes", 1, "tested_positive"),
    "heart-statlog": ("heart-statlog", 1, "present"),
    "ionosphere": ("ionosphere", 1, "b"),
    "sonar": ("sonar", 1, "Mine"),
    "breast-w": ("breast-w", 1, "malignant"),
    "wdbc": ("wdbc", 1, "2"),
    "spambase": ("spambase", 1, "1"),
    "monks1": ("monks-problems-1", 1, "1"),
    "monks2": ("monks-problems-2", 1, "1"),
    "monks3": ("monks-problems-3", 1, "1"),
    "car": ("car", 1, lambda t: t != "unacc"),
    "banknote": ("banknote-authentication", 1, "2"),
    "blood": ("blood-transfusion-service-center", 1, "2"),
    "ilpd": ("ilpd", 1, "1"),
    "phoneme": ("phoneme", 1, "2"),
    "kc1": ("kc1", 1, "true"),
    "pc1": ("pc1", 1, "true"),
    "qsar": ("qsar-biodeg", 1, "2"),
    "spect": ("SPECT", 1, "1"),
    "haberman": ("haberman", 1, "2"),
    "churn": ("churn", 1, "1"),
    "balance": ("balance-scale", 1, "L"),
    "climate": ("climate-model-simulation-crashes", 4, "1"),
}


def fetch(name, version):
    try:
        return fetch_openml(name=name, version=version, as_frame=True, parser="pandas")
    except TypeError:
        return fetch_openml(name=name, version=version, as_frame=True, parser="liac-arff")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/x6")
    ap.add_argument("--only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for key, (name, ver, pos) in DATASETS.items():
        if a.only and key not in a.only.split(","):
            continue
        if os.path.exists(os.path.join(a.out, key + ".json")):
            continue
        try:
            b = fetch(name, ver)
        except Exception as e:  # noqa: BLE001
            print(key, "FAILED", repr(e)[:200], flush=True)
            continue
        t = b.target.astype(str).str.strip("'\" ")
        y = (pos(t) if callable(pos) else (t == pos)).to_numpy().astype(np.uint8)
        if y.min() == y.max():
            print(key, "FAILED: one class; target values", t.value_counts().head().to_dict(), flush=True)
            continue
        X, items = binarise(b.data)
        with open(os.path.join(a.out, key + ".dat"), "w") as f:
            np.savetxt(f, np.concatenate([X, y[:, None]], 1), fmt="%d", delimiter=" ")
        meta = dict(name=key, openml=name, version=ver, openml_id=int(b.details["id"]), n=int(len(y)),
                    m=int(X.shape[1]), pos_rate=float(y.mean()), features=int(b.data.shape[1]), items=items)
        json.dump(meta, open(os.path.join(a.out, key + ".json"), "w"), indent=1)
        print(key, X.shape, f"pos {y.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
