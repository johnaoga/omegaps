#!/usr/bin/env python3
"""X1 real data: download six OpenML datasets with 1e5 to 1e6 rows and binarise them.

Binarisation (CP4IM style): a nominal feature, or a numeric one with at most 10 distinct
values, gives one item per value with support >= 1 %; a numeric feature gives one item per
quintile interval. Missing values give no item. The label is one class against the rest.
Each dataset is split once into 80 % train / 20 % test (stratified, seed 42) and written as
data/x1/<name>_{train,test}.ombp with data/x1/<name>.json (item names, sizes, positive rate).

  python relax/x1_data.py --out data/x1            # all six
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.datasets import fetch_openml  # noqa: E402

from omegaps_relax.ls import write_ombp  # noqa: E402

# name: (OpenML id, positive-class test on the target column)
DATASETS = {
    "covtype": (1596, lambda t: t.astype(str) == "2"),            # lodgepole pine vs rest (49 %)
    "census": (42750, lambda t: t.astype(str).str.contains("50000\\+")),  # income > 50k (6 %)
    "poker": (1567, lambda t: t.astype(str) != "1"),              # any hand vs nothing (class 1, 50 %)
    "airlines": (1169, lambda t: t.astype(str) == "1"),           # flight delayed (45 %)
    "diabetes": (4541, lambda t: t.astype(str) != "NO"),          # readmitted (46 %)
    "higgs": (42769, lambda t: t.astype(str).isin(["1", "1.0"])),  # signal (53 %)
}


def binarise(df: pd.DataFrame, min_support=0.01, bins=5):
    cols, names = [], []
    n = len(df)
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype)
        if numeric and s.nunique(dropna=True) > 10:
            v = s.astype(float).to_numpy()
            qs = np.unique(np.nanquantile(v, np.linspace(0, 1, bins + 1)[1:-1]))
            edges = np.concatenate([[-np.inf], qs, [np.inf]])
            for lo, hi in zip(edges[:-1], edges[1:]):
                col = (v > lo) & (v <= hi)
                if col.sum() >= min_support * n and col.sum() < n:
                    cols.append(col)
                    names.append(f"{c} in ({lo:.4g},{hi:.4g}]")
        else:
            vals = s.astype(str).where(s.notna(), None)
            for val, cnt in vals.value_counts().items():
                if val in ("nan", "None", "?") or cnt < min_support * n or cnt == n:
                    continue
                cols.append((vals == val).to_numpy())
                names.append(f"{c}={val}")
    X = np.stack(cols, 1).astype(np.uint8)
    return X, names


def stratified_split(y, frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    test = np.zeros(len(y), bool)
    for v in (0, 1):
        idx = np.flatnonzero(y == v)
        rng.shuffle(idx)
        test[idx[: int(round(frac * len(idx)))]] = True
    return ~test, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/x1")
    ap.add_argument("--only")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, (did, pos) in DATASETS.items():
        if a.only and name not in a.only.split(","):
            continue
        meta_p = os.path.join(a.out, name + ".json")
        if os.path.exists(meta_p):
            print(name, "exists")
            continue
        if name == "covtype":  # its ARFF trips sklearn's parser; same data from sklearn's own copy
            from sklearn.datasets import fetch_covtype
            b = fetch_covtype(as_frame=True)
        else:
            try:
                b = fetch_openml(data_id=did, as_frame=True, parser="pandas")
            except TypeError:  # integer-coded nominal values trip the pandas ARFF parser
                b = fetch_openml(data_id=did, as_frame=True, parser="liac-arff")
        df, target = b.data, b.target
        if name == "poker":  # suits and ranks of the five cards are nominal
            df = df.astype(int).astype(str)
        if target is None:
            raise SystemExit(f"{name}: no default target")
        y = pos(target).to_numpy().astype(np.uint8)
        X, names = binarise(df)
        tr, te = stratified_split(y)
        write_ombp(os.path.join(a.out, name + "_train.ombp"), X[tr], y[tr])
        write_ombp(os.path.join(a.out, name + "_test.ombp"), X[te], y[te])
        meta = dict(name=name, openml_id=did, n=int(len(y)), n_train=int(tr.sum()), n_test=int(te.sum()),
                    m=int(X.shape[1]), pos_rate=float(y.mean()), target=str(b.target_names),
                    features=int(df.shape[1]), items=names)
        with open(meta_p, "w") as f:
            json.dump(meta, f, indent=1)
        print(name, X.shape, f"pos {y.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
