#!/usr/bin/env python3
"""Convert the CP4IM datasets shipped with pydl8.5 (label first) to omegaps .dat (label last).

  git clone --depth 1 https://github.com/aia-uclouvain/pydl8.5.git /tmp/pydl85
  python relax/convert_cp4im.py /tmp/pydl85/datasets data/cp4im
"""
import os
import sys

import numpy as np

NAMES = {"audi": "audiology", "aust": "australian-credit", "hecl": "heart-cleveland", "hepa": "hepatitis",
         "krkp": "kr-vs-kp", "lymp": "lymph", "mush": "mushroom", "prtu": "primary-tumor", "soyb": "soybean",
         "spli": "splice-1", "ttt": "tic-tac-toe", "vote": "vote", "zoo": "zoo-1"}

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    for short, fn in NAMES.items():
        a = np.loadtxt(os.path.join(src, f"{fn}.txt"), dtype=np.int8)
        y, X = a[:, 0], a[:, 1:]
        assert set(np.unique(a)) <= {0, 1}, fn
        with open(os.path.join(dst, f"{short}.dat"), "w") as f:
            f.write(f"# CP4IM {fn} (from pydl8.5 datasets); label moved to the last column\n")
            for xi, yi in zip(X, y):
                f.write(" ".join(map(str, xi)) + f" {yi}\n")
        print(f"{short:5s} n={X.shape[0]:5d} m={X.shape[1]:4d} pos={y.mean():.2f}")
