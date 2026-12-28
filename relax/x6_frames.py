#!/usr/bin/env python3
"""Cache the raw tables of the X6 datasets (data/x6frames/<name>.pkl) for fold-wise binarisation.

Fetches each dataset as relax/x6_data.py did, checks that the labels equal data/x6/<name>.dat and
that the encoder fit on ALL rows reproduces the .dat matrix exactly (so the only change in the
fold-wise runs is that the encoder no longer sees the held-out rows), then reports how many
training bits change on each fold when the encoder is fit on the training rows only.

  python relax/x6_frames.py            # login node (needs internet)
"""
from __future__ import annotations

import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402
from omegaps_relax import encode as E  # noqa: E402
from x6_data import DATASETS, fetch  # noqa: E402


def main():
    os.makedirs(E.FRAMES, exist_ok=True)
    for key, (name, ver, pos) in DATASETS.items():
        X, y = D.load_dat(os.path.join("data/x6", key + ".dat"))
        fp = E.frame_path(key)
        if not os.path.exists(fp):
            b = fetch(name, ver)
            t = b.target.astype(str).str.strip("'\" ")
            y2 = (pos(t) if callable(pos) else (t == pos)).to_numpy().astype(np.uint8)
            with open(fp + ".tmp", "wb") as f:
                pickle.dump(dict(df=b.data.reset_index(drop=True), y=y2, openml=name, version=ver), f)
            os.replace(fp + ".tmp", fp)
        df, y2 = E.load_frame(key)
        assert (y2 == y).all(), key
        Xall = E.transform(E.fit(df), df)
        assert Xall.shape == X.shape and (Xall == X).all(), f"{key}: global encoding differs from the .dat"
        folds = D.stratified_folds(y, 10, D.CV_SEED)
        R = E.RawData(df, key)
        dm, dbits = [], []
        for i in range(10):
            Xtr, _, Xte, _ = D.train_test(R, y, folds, i)
            Gtr, _, _, _ = D.train_test(X, y, folds, i)
            dm.append(Xtr.shape[1] - X.shape[1])
            dbits.append(int((Xtr != Gtr).sum()) if Xtr.shape == Gtr.shape else -1)
        print(f"{key:14s} n={len(y):5d} m={X.shape[1]:3d}  items per fold vs global {min(dm):+d}..{max(dm):+d}  "
              f"train bits changed (same m) {[b for b in dbits]}", flush=True)


if __name__ == "__main__":
    main()
