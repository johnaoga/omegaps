"""Fold-wise binarisation: the encoder is fit on the training rows only (audit A3).

The X6 datasets were binarised once on the whole table (relax/x1_data.binarise): quintile cut
points, category lists and the 1 % support filter all saw the held-out rows. Here the same rules
are fit on a training part and applied, frozen, to the held-out part. Fit on all rows, the
encoder reproduces data/x6/<name>.dat exactly (checked by relax/x6_frames.py).

A RawData is accepted wherever omegaps_relax.data.train_test takes a matrix X: it then encodes
fold by fold. RawData.subset(rows) keeps the raw rows, so that inner CV splits are encoded on
their own inner training part too.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

FRAMES = "data/x6frames"


def fit(df: pd.DataFrame, min_support=0.01, bins=5):
    """The encoder spec: per column, ('num', edges) intervals or ('cat', values) indicators."""
    spec = []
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
                    spec.append((c, "num", float(lo), float(hi), f"{c} in ({lo:.4g},{hi:.4g}]"))
        else:
            vals = s.astype(str).where(s.notna(), None)
            for val, cnt in vals.value_counts().items():
                if val in ("nan", "None", "?") or cnt < min_support * n or cnt == n:
                    continue
                spec.append((c, "cat", val, None, f"{c}={val}"))
    return spec


def transform(spec, df: pd.DataFrame):
    cols = []
    for c, kind, a, b, _ in spec:
        s = df[c]
        if kind == "num":
            v = s.astype(float).to_numpy()
            cols.append((v > a) & (v <= b))
        else:
            vals = s.astype(str).where(s.notna(), None)
            cols.append((vals == a).to_numpy())
    if not cols:
        return np.zeros((len(df), 0), np.uint8)
    return np.stack(cols, 1).astype(np.uint8)


class RawData:
    """Raw rows of one dataset; binarised per training part."""

    def __init__(self, df, name=""):
        self.df = df.reset_index(drop=True)
        self.name = name

    def __len__(self):
        return len(self.df)

    def subset(self, rows):
        return RawData(self.df.iloc[np.asarray(rows)], self.name)

    def encode(self, train, *others):
        spec = fit(self.df.iloc[train])
        return (transform(spec, self.df.iloc[train]),) + tuple(transform(spec, self.df.iloc[o]) for o in others)


def frame_path(name, root="."):
    return os.path.join(root, FRAMES, name + ".pkl")


def load_frame(name, root="."):
    with open(frame_path(name, root), "rb") as f:
        d = pickle.load(f)
    return d["df"], d["y"]
