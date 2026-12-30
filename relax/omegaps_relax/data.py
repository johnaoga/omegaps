"""Data loading and cross-validation splits, identical to omegaps (src/data)."""
from __future__ import annotations

import numpy as np

MASK64 = (1 << 64) - 1
CV_SEED = 42


def load_dat(path, has_labels: bool = True):
    """Load a CP4IM ``.dat`` file (0/1 tokens, '#' comments; last column = label).

    Returns ``(X, y)`` with X an ``n x m`` uint8 array and y a length-n uint8 array
    (``None`` when ``has_labels`` is False).
    """
    if str(path).endswith(".ombp"):  # packed format of omegaps_relax.ls.write_ombp
        with open(path, "rb") as f:
            assert f.read(4) == b"OMBP", path
            n, m = (int(v) for v in np.frombuffer(f.read(16), dtype="<u8"))
            buf = np.fromfile(f, dtype=np.uint8).reshape(n, m + 1)
        if has_labels:
            return buf[:, :-1].copy(), buf[:, -1].copy()
        return buf.copy(), None
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rows.append([int(t) for t in s.split()])
    a = np.asarray(rows, dtype=np.uint8)
    if not set(np.unique(a)) <= {0, 1}:
        raise ValueError(f"{path}: non-binary token")
    if has_labels:
        return a[:, :-1].copy(), a[:, -1].copy()
    return a, None


class SplitMix64:
    """Same generator as omegaps' ``data::cv::SplitMix64``."""

    def __init__(self, seed: int):
        self.s = seed & MASK64

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def shuffle(self, xs: list) -> None:
        for i in range(len(xs) - 1, 0, -1):
            j = self.next_u64() % (i + 1)
            xs[i], xs[j] = xs[j], xs[i]


def stratified_folds(y, k: int, seed: int = CV_SEED):
    """Test-index lists of k stratified folds, exactly as omegaps computes them.

    Positives, negatives (and unlabelled, if y is None) are shuffled separately with one
    shared generator and dealt round-robin with a single counter.
    """
    groups = [[], [], []]
    if isinstance(y, int):  # unlabelled: y is the number of transactions
        groups[2] = list(range(y))
    else:
        for t in range(len(y)):
            groups[0 if y[t] == 1 else 1].append(t)
    rng = SplitMix64(seed)
    folds = [[] for _ in range(k)]
    nxt = 0
    for g in groups:
        rng.shuffle(g)
        for t in g:
            folds[nxt % k].append(t)
            nxt += 1
    return [sorted(f) for f in folds]


def train_test(X, y, folds, i):
    """Fold i as (Xtr, ytr, Xte, yte). X may be an encode.RawData: it is then binarised on the
    training rows only and the held-out rows are encoded with the frozen encoder."""
    test = np.asarray(folds[i])
    mask = np.ones(len(X), bool)
    mask[test] = False
    train = np.flatnonzero(mask)
    yt, ye = (y[train] if y is not None else None), (y[test] if y is not None else None)
    if hasattr(X, "encode"):
        Xtr, Xte = X.encode(train, test)
        return Xtr, yt, Xte, ye
    return X[train], yt, X[test], ye


def train_part(X, folds, i):
    """The training rows of fold i, raw if X is an encode.RawData (for inner CV inside them)."""
    test = np.asarray(folds[i])
    mask = np.ones(len(X), bool)
    mask[test] = False
    train = np.flatnonzero(mask)
    return X.subset(train) if hasattr(X, "subset") else X[train]


def load_source(path):
    """(X, y) for a .dat file; X is an encode.RawData (fold-wise binarisation) when the raw table
    of the dataset exists in <data>/x6frames (next to the dataset's folder) and OMEGAPS_GLOBAL_BINS is not
    set. CP4IM data are a fixed pre-binarised benchmark and load as before."""
    import os
    import pickle
    name = os.path.splitext(os.path.basename(path))[0]
    fp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "x6frames", name + ".pkl")
    X, y = load_dat(path)
    if os.environ.get("OMEGAPS_REQUIRE_FRAMES") and os.path.basename(os.path.dirname(os.path.abspath(path))) == "x6":
        assert os.path.exists(fp), f"fold-wise binarisation required but {fp} is missing"
    if os.path.exists(fp) and not os.environ.get("OMEGAPS_GLOBAL_BINS"):
        from . import encode as E
        with open(fp, "rb") as f:
            d = pickle.load(f)
        assert len(d["y"]) == len(y) and (np.asarray(d["y"]) == y).all(), f"{name}: frame labels differ from {path}"
        return E.RawData(d["df"], name), y
    return X, y
