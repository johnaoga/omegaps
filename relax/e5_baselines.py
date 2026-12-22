#!/usr/bin/env python3
"""E5: rule-set and rule-list baselines on the omegaps 10-fold CV split (stratified, seed 42).

One call = one (dataset, method), all folds; one JSON line per fold with train / test accuracy,
model size (#rules, #literals) and fit time. Methods:

  ripper    RIPPER (wittgenstein)                                   rule set
  brs       Bayesian Rule Sets (imodels)                            rule set
  drnet     DR-Net, Qiao et al. 2021 (github Joeyonng/decision-rules-network)  rule set
  corels    CORELS (pycorels), max_card 2                           rule list
  greedyrl  greedy rule list (imodels)                              rule list
  rlnet     RL-Net, Dierckx et al. 2023 (github luciledierckx/RLNet), 5 and 10 rules  rule list
  cart3/5   CART, depth 3 / 5 (scikit-learn)                        tree
  dl85_*    see e6_trees.py

Our methods on the same split: sweep.py --grid e10 / e5s (gradient), omegaps --cv-folds (greedy,
HiGHS) and run_grb.py --cv-folds (Gurobi).
DR-Net and RL-Net are imported from $BASELINES_DIR (hpc/setup_baselines.sh clones them).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from omegaps_relax import data as D  # noqa: E402

BASE = os.environ.get("BASELINES_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build_deps"))


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


# ----------------------------------------------------------------------------- methods
def fit_ripper(Xtr, ytr, seed):
    import pandas as pd
    import wittgenstein as lw
    cols = [f"f{j}" for j in range(Xtr.shape[1])]
    clf = lw.RIPPER(random_state=seed)
    df = pd.DataFrame(Xtr, columns=cols)
    df["y"] = ytr
    clf.fit(df, class_feat="y", pos_class=1)
    rules = clf.ruleset_.rules
    size = dict(n_rules=len(rules), n_literals=int(sum(len(r.conds) for r in rules)))
    pred = lambda X: np.asarray(clf.predict(pd.DataFrame(X, columns=cols))).astype(int)  # noqa: E731
    return pred, size


def fit_corels(Xtr, ytr, seed):
    from corels import CorelsClassifier
    clf = CorelsClassifier(max_card=2, c=0.001, n_iter=1_000_000, verbosity=[], max_length=10)
    clf.fit(Xtr, ytr)
    rl = clf.rl()
    rules = rl.rules[:-1]  # last one is the default
    size = dict(n_rules=len(rules), n_literals=int(sum(len(r["antecedents"]) for r in rules)))
    return (lambda X: np.asarray(clf.predict(X)).astype(int)), size


def fit_brs(Xtr, ytr, seed):
    from imodels import BayesianRuleSetClassifier
    clf = BayesianRuleSetClassifier(n_rules=1000, num_iterations=1000, random_state=seed)
    clf.fit(Xtr, ytr)
    rules = getattr(clf, "rules_", [])
    nlit = 0
    for r in rules:
        nlit += len(r) if isinstance(r, (list, tuple, set)) else str(r).count(" and ") + 1
    size = dict(n_rules=len(rules), n_literals=int(nlit))
    return (lambda X: np.asarray(clf.predict(X)).astype(int)), size


def fit_greedyrl(Xtr, ytr, seed):
    from imodels import GreedyRuleListClassifier
    clf = GreedyRuleListClassifier(max_depth=5)
    clf.fit(Xtr, ytr)
    rules = getattr(clf, "rules_", [])
    size = dict(n_rules=len(rules), n_literals=len(rules))  # one test per rule
    return (lambda X: (np.asarray(clf.predict(X)) > 0.5).astype(int)), size


def fit_cart(depth):
    def f(Xtr, ytr, seed):
        from sklearn.tree import DecisionTreeClassifier
        clf = DecisionTreeClassifier(max_depth=depth, random_state=seed).fit(Xtr, ytr)
        t = clf.tree_
        leaves = np.flatnonzero(t.children_left == -1)
        depth_of = np.zeros(t.node_count, int)
        for nd in range(t.node_count):
            for ch in (t.children_left[nd], t.children_right[nd]):
                if ch != -1:
                    depth_of[ch] = depth_of[nd] + 1
        size = dict(n_rules=int(len(leaves)), n_literals=int(depth_of[leaves].sum()),
                    n_internal=int(t.node_count - len(leaves)))
        return (lambda X: clf.predict(X).astype(int)), size
    return f


def _import_drnet():
    if "torchvision" not in sys.modules:
        try:
            import torchvision  # noqa: F401
        except Exception:
            sys.modules["torchvision"] = types.ModuleType("torchvision")  # imported but unused
    sys.path.insert(0, os.path.join(BASE, "decision-rules-network"))
    import DRNet as M
    return M


def fit_drnet(Xtr, ytr, seed, epochs=2000):
    import torch
    M = _import_drnet()
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = M.DRNet(Xtr.shape[1], 50, 1)
    tr = torch.utils.data.TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                                        torch.tensor(ytr, dtype=torch.float32))
    bs = int(min(400, max(16, len(Xtr) // 4)))
    import contextlib
    import io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        M.train(net, tr, tr, device="cpu", lr=1e-2, epochs=epochs, batch_size=bs,
                and_lam=1e-2, or_lam=1e-5, num_alter=500)
    rules = net.get_rules()
    rules = np.asarray(rules) if len(rules) else np.zeros((0, Xtr.shape[1]))
    size = dict(n_rules=int(len(rules)), n_literals=int((rules != 0.5).sum()))
    return (lambda X: net.predict(X).astype(int)), size


def fit_rlnet(n_rules):
    def f(Xtr, ytr, seed, epochs=2000):
        import contextlib
        import io

        import torch
        from sklearn.model_selection import train_test_split
        sys.path.insert(0, os.path.join(BASE, "RLNet"))
        import networkTorch_multiClass as M
        torch.manual_seed(seed)
        np.random.seed(seed)
        Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, shuffle=True, stratify=ytr,
                                          random_state=seed)
        model = M.Network(Xa.shape[1], n_rules, 2, loc_mean=0)
        bs = max(8, int(Xa.shape[0] * 0.05))
        with contextlib.redirect_stdout(io.StringIO()):
            nb_cond, best_epoch = M.train(model, Xa, ya, Xv, yv, bs, 2, learning_rate=0.005,
                                          lambda_and=1e-4, epochs=epochs, device="cpu", callback=True,
                                          class_weights=True, limit=min(1000, epochs // 2),
                                          l2_lambda=1e-4)
        W = model.and_layer.masked_weight().detach().numpy()
        used = (W != 0).any(1)
        size = dict(n_rules=int(used.sum()), n_literals=int(nb_cond), best_epoch=int(best_epoch))
        return (lambda X: M.predict(model, X).numpy().astype(int)), size
    return f


METHODS = {"ripper": fit_ripper, "corels": fit_corels, "brs": fit_brs, "greedyrl": fit_greedyrl,
           "cart3": fit_cart(3), "cart5": fit_cart(5), "drnet": fit_drnet,
           "rlnet5": fit_rlnet(5), "rlnet10": fit_rlnet(10)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--only-fold", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per fold")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    X, y = D.load_dat(a.data)
    ds = os.path.splitext(os.path.basename(a.data))[0]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["dataset"], r["method"], r["fold"]))
    folds = D.stratified_folds(y, a.folds, D.CV_SEED)
    signal.signal(signal.SIGALRM, _alarm)
    for i in range(a.folds):
        if a.only_fold is not None and i != a.only_fold:
            continue
        if (ds, a.method, i) in done:
            continue
        Xtr, ytr, Xte, yte = D.train_test(X, y, folds, i)
        row = dict(dataset=ds, method=a.method, fold=i, seed=a.seed, n_train=int(len(ytr)))
        t0 = time.time()
        signal.alarm(a.timeout)
        try:
            pred, size = METHODS[a.method](Xtr, ytr, a.seed)
            signal.alarm(0)
            row.update(fit_s=time.time() - t0, **size,
                       train_acc=float((pred(Xtr) == ytr).mean()), test_acc=float((pred(Xte) == yte).mean()))
        except Timeout:
            row.update(error="timeout", fit_s=time.time() - t0)
        except Exception as e:  # record and continue with the next fold
            signal.alarm(0)
            row.update(error=repr(e)[:500], fit_s=time.time() - t0)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
