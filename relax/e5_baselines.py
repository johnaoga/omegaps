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
  checklist predictive checklist (Zhang et al. 2021), authors' MIP with CBC, <= 10 items   one m-of-n gate
  loh5/64   Logic of Hypotheses (Bizzaro et al. 2026), authors' AndOrModel as a DNF of 5 / 64 terms
  dibrl     DiBRL (Xue et al. 2026): our reimplementation from the paper (no public code), 32 AND + 32 OR units
  dibrl8    the same with 8 + 8 units (closer to the size of the other rule models)
  rulenaps-car  RuleNaps (Paulus et al. 2026, authors' code) rules with a label consequent, used as
            class-association rules (adaptation: RuleNaps itself is unsupervised)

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
    clf = CorelsClassifier(max_card=2, c=0.001, n_iter=1_000_000, verbosity=[])
    clf.fit(Xtr, ytr)
    rl = clf.rl()
    rules = rl.rules[:-1]  # last one is the default
    size = dict(n_rules=len(rules), n_literals=int(sum(len(r["antecedents"]) for r in rules)))
    return (lambda X: np.asarray(clf.predict(X)).astype(int)), size


def fit_brs(Xtr, ytr, seed):
    from imodels import BayesianRuleSetClassifier
    clf = BayesianRuleSetClassifier(n_rules=1000, num_iterations=1000, maxlen=3, random_state=seed)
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


def _stub(name):
    """Empty stand-in for an import a baseline does at module level but never uses here."""
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)


def fit_checklist(max_items=10, time_limit=600):
    """Predictive checklist (Zhang et al. 2021, github MLforHealth/predictive_checklists): the
    authors' MIP with 0-1 loss, solved by CBC through python-mip (CPLEX is not available), at most
    `max_items` items, any threshold M. A checklist is one m-of-n gate over positive items."""
    def f(Xtr, ytr, seed):
        import pandas as pd
        _stub("optbinning")
        # IPChecklists.utils subclasses CPLEX callbacks at import; CPLEX is not used (CBC is)
        _stub("cplex")
        cb = types.ModuleType("cplex.callbacks")
        for n in ("IncumbentCallback", "HeuristicCallback", "MIPInfoCallback"):
            setattr(cb, n, type(n, (), {}))
        sys.modules.setdefault("cplex.callbacks", cb)
        sys.modules["cplex"].callbacks = sys.modules["cplex.callbacks"]
        _stub("imblearn")  # only used for oversampling helpers
        ov = types.ModuleType("imblearn.over_sampling")
        ov.RandomOverSampler = None
        sys.modules.setdefault("imblearn.over_sampling", ov)
        sys.path.insert(0, os.path.join(BASE, "predictive_checklists"))
        from IPChecklists.dataset import BinaryDataset
        from IPChecklists.model_pythonmip import ChecklistMIP
        from IPChecklists.constraints_pythonmip import MaxNumFeatureConstraint
        cols = [f"f{j}" for j in range(Xtr.shape[1])]
        df = pd.DataFrame(Xtr.astype(int), columns=cols)
        df["y"] = ytr.astype(int)
        ds = BinaryDataset(df, target_name="y", pos_label=1, already_binarized=True)
        mip = ChecklistMIP(ds, cost_func="01", solver="CBC")
        mip.build_problem(N_constraint=MaxNumFeatureConstraint("<=", max_items))
        # The authors' solve() with the search-progress log off: python-mip calls that log's callback
        # from a CBC thread with no Python thread state, which aborts the process on some instances
        # (hepa, lymp, spli: "PyGILState_Release ... no thread-state"). The gap comes from the
        # objective bound instead of the log. Same settings as solve(): 1 thread, emphasis 1, seed 42.
        mdl = mip.m_vars["model"]
        mdl.store_search_progress_log = False
        mdl.threads, mdl.emphasis, mdl.seed, mdl.verbose = 1, 1, 42, 0
        mdl.optimize(max_seconds=time_limit)
        if not mdl.num_solutions:
            raise RuntimeError("checklist MIP: no feasible solution within the time limit")
        mip.solved = True
        mip.lamb = np.array([v.x for v in mip.m_vars["lamb"]])
        mip.M = mip.m_vars["M"].x
        mip.N = mip.m_vars["N"].x
        ub, lb = mdl.objective_value, mdl.objective_bound
        gap = 1.0 if ub == 0 else float((ub - lb) / ub)  # the authors' get_optimality_gap formula
        # Checklist() reads the progress log for its summary: give it the final bounds as one row
        mip.get_progress_logs = lambda: pd.DataFrame(dict(t=[float(time_limit)], lb=[lb], ub=[ub]))
        chk = mip.to_checklist()
        used = [cols.index(c) for c in chk.get_selected_cols()]
        M = int(chk.M)
        size = dict(n_rules=1, n_literals=len(used), threshold=M, mip_gap=gap)
        pred = lambda X: (X[:, used].sum(1) >= M).astype(int) if used else np.full(len(X), int(M <= 0))  # noqa: E731
        return pred, size
    return f


def fit_loh(hidden, epochs=200, lr=0.0766, noise_w=0.4885, temp0=0.8084, temp_decay=0.9973, min_temp=0.3045,
            batch=256, negations=False):
    """Logic of Hypotheses (Bizzaro et al., KR 2026; github dbizzaro/LoH): their AndOrModel as a DNF
    (AND layer of `hidden` units, then OR, one output as in their --dnf --binaryclassification runs),
    Gumbel-noise training with temperature annealing as in their uciml_experiment.py. Fixed
    hyperparameters: the median of their tuned DNF configurations (experiments/results/
    uciml_results_dnf.json, 6 datasets); no per-dataset tuning. No negations, as in all their reported
    runs: with negations the model collapsed to a constant prediction on every dataset we tried
    (results kept as loh5-neg / loh64-neg), and our binarisation already holds each item's complement.
    Prediction: the evaluated model rounded at 0.5, as in their predict()."""
    def f(Xtr, ytr, seed):
        import torch
        for name in ("wandb", "ucimlrepo"):
            _stub(name)
        sys.modules["ucimlrepo"].fetch_ucirepo = None
        sys.path.insert(0, os.path.join(BASE, "LoH"))
        from models import AndOrModel
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(1)
        X = torch.tensor(Xtr, dtype=torch.float)
        Y = torch.tensor(ytr, dtype=torch.float).reshape(-1, 1)
        model = AndOrModel([Xtr.shape[1], hidden, 1], None, torch.device("cpu"), "and", negations)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        crit = torch.nn.BCELoss()
        temp = temp0
        g = torch.Generator().manual_seed(seed)
        model.train()
        for ep in range(epochs):
            perm = torch.randperm(len(X), generator=g)
            for b0 in range(0, len(X), batch):
                idx = perm[b0:b0 + batch]
                opt.zero_grad()
                out = model(X[idx], noise_w, temp)
                loss = crit(out.clamp(1e-6, 1 - 1e-6), Y[idx])
                loss.backward()
                opt.step()
            if temp > min_temp:
                temp *= temp_decay
        model.eval()

        def pred(Xe):
            with torch.no_grad():
                o = model(torch.tensor(Xe, dtype=torch.float))
            return torch.round(o).reshape(-1).numpy().astype(int)
        return pred, dict(n_rules=hidden, n_literals=None)
    return f


def sparse_columns(Xtr):
    """The sparse binarization: keep the items whose training support is at most 1/2. On every
    CP4IM dataset here each dropped item is a function of the kept ones (it is the complement of a
    binary attribute's other item, or the most frequent value of a one-hot group), so no information
    is lost; the density falls from 0.18-0.50 to 0.07-0.33."""
    return np.flatnonzero(Xtr.mean(0) <= 0.5)


def rulenaps_rules(Xtr, ytr, seed, epochs=50, workdir=None, hor=0.3, ver=0.5, psi=0.5, hidden=-1, lr=0.001,
                   sparse=False, batch=32):
    """RuleNaps (Paulus, Fischer, Vreeken, KDD 2026; github s8lu/rulenaps, tag KDD) on the training
    fold with the label as two extra items (m: y = 1, m + 1: y = 0), with the configuration of the
    authors' experiment scripts and their rule extraction (dynamic thresholds, tau 0.2, delta 0.01).
    `sparse` keeps only items of support <= 1/2 (sparse_columns). Returns [(head, tail)] as lists of
    original item indices. Not used in E5: see relax/analysis/rulenaps_sanity.py."""
    import tempfile
    import torch
    src = os.path.join(BASE, "rulenaps", "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import utils.seed  # noqa: F401  (rulenaps' own package "utils")
    from model.parameters import NetworkParameters
    from model.network import learn_destructive_net
    from utils.result_generation import binarize_tensor_with_dynamic_thresholds
    utils.seed.fix_random_seed(seed)
    torch.set_num_threads(1)
    m_full = Xtr.shape[1]
    cols = sparse_columns(Xtr) if sparse else np.arange(m_full)
    Xtr = Xtr[:, cols]
    m = Xtr.shape[1]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(Xtr))
    wd = workdir or tempfile.mkdtemp(prefix="rulenaps_")
    path = os.path.join(wd, "train.dat")
    with open(path, "w") as f:
        for i in order:
            items = np.flatnonzero(Xtr[i]).tolist() + [m if ytr[i] == 1 else m + 1]
            f.write(" ".join(map(str, items)) + "\n")
    cpu = torch.device("cpu")
    # BASE_PARAMETERS of the authors' utils/experiments/experiments.py (the configuration behind the
    # paper's experiments: loss_version 2, psi 0.5, tail decay 0.3, duplicate regularisation 1),
    # not main.py's defaults (loss_version 0, psi 1, outside the paper's range (0, 1/2]).
    P = NetworkParameters(data_file=path, learning_rate=lr, gamma=1.0, horizontal_weight_decay_head=hor,
                          vertical_weight_decay_head=ver, vertical_weight_decay_tail=0.3, epochs=epochs,
                          hidden_dim_head=hidden, hidden_dim_tail=1, train_set_size=0.9, validation_set_size=0.1,
                          train_batch_size=batch, validation_batch_size=64, log_interval=10000,
                          base_name=os.path.join(wd, "train"), device_cpu=cpu, device_gpu=cpu,
                          ground_truth_file=None, path_to_model=None, loss_version=2, psi=psi, disable_bias=True,
                          duplicate_regularization_rate=1.0, perform_validation_runs=True, verbose=False,
                          save_weights=False, learning_rate_pretraining=0.01, epochs_pretraining=0)
    _, weights_head, _, _, _ = learn_destructive_net(P)
    with torch.no_grad():
        hb, tb = binarize_tensor_with_dynamic_thresholds(weights_head, masking_threshold=0.2, dynamic_threshold_delta=0.01)
    rules = []
    for hn, tn in zip(hb, tb):
        h = torch.nonzero(hn).view(-1).tolist()
        t = torch.nonzero(tn).view(-1).tolist()
        if h or t:
            back = lambda L: [int(cols[i]) if i < m else m_full + (i - m) for i in L]
            rules.append((back(h), back(t)))  # original item indices; labels are m_full, m_full + 1
    return rules


RULENAPS_GRID = [dict(hor=0.3, ver=0.5, lr=1e-3, epochs=20),   # authors' main.py defaults
                 dict(hor=0.0, ver=0.0, lr=1e-2, epochs=50),
                 dict(hor=0.01, ver=0.01, lr=1e-2, epochs=50)]


def _car_classifier(rules, Xtr, ytr, m):
    """Class-association rules: RuleNaps rules whose tail holds a label item (m: y = 1, m + 1: y = 0)
    and whose head holds none, each weighted by its training confidence; a row gets the class of
    its most confident firing rule, the majority class if none fires."""
    cls = []
    for h, t in rules:
        if any(i >= m for i in h):
            continue
        for lab_item, lab in ((m, 1), (m + 1, 0)):
            if lab_item in t:
                fire = Xtr[:, h].all(1) if h else np.ones(len(Xtr), bool)
                if fire.sum():
                    cls.append((h, lab, float((ytr[fire] == lab).mean())))
    maj = int(ytr.mean() >= 0.5)

    def pred(X):
        best = np.full(len(X), -1.0)
        out = np.full(len(X), maj)
        for h, lab, conf in cls:
            fire = X[:, h].all(1) if h else np.ones(len(X), bool)
            upd = fire & (conf > best)
            out[upd] = lab
            best[upd] = conf
        return out
    return pred, cls


def fit_rulenaps_car(Xtr, ytr, seed, sparse=False):
    """RuleNaps (authors' code) adapted to classification: the label is two extra items and the
    mined rules with a label consequent act as class-association rules. The configuration is
    chosen from RULENAPS_GRID by accuracy on an inner 20 % split of the training fold (ties: the
    first, i.e. the authors' defaults), then refit on the whole fold."""
    m = Xtr.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xtr))
    cut = int(0.8 * len(idx))
    a, b = idx[:cut], idx[cut:]
    best = None
    for gi, cfg in enumerate(RULENAPS_GRID):
        rules = rulenaps_rules(Xtr[a], ytr[a], seed, sparse=sparse, **cfg)
        pred, _ = _car_classifier(rules, Xtr[a], ytr[a], m)
        acc = float((pred(Xtr[b]) == ytr[b]).mean())
        if best is None or acc > best[0]:
            best = (acc, gi)
    cfg = RULENAPS_GRID[best[1]]
    rules = rulenaps_rules(Xtr, ytr, seed, sparse=sparse, **cfg)
    pred, cls = _car_classifier(rules, Xtr, ytr, m)
    return pred, dict(n_rules=len(cls), n_literals=int(sum(len(h) for h, _, _ in cls)),
                      n_rules_mined=len(rules), n_rules_with_label=int(sum(any(i >= m for i in h + t) for h, t in rules)),
                      rulenaps_cfg=best[1], inner_acc=best[0])


def fit_dibrl(n_and=32, n_or=32, epochs=200, lr=0.01, weight_decay=1e-4, batch=256, max_m=0.5, drw_frac=0.8):
    """DiBRL (Xue et al., PAKDD 2026). No public code: our reimplementation from the paper, section 3.
    Input bits and their negations; one logic layer of n_and conjunction and n_or disjunction units
    with masks phi_AND = 1 - (1 - z) W, phi_OR = z W, min / max aggregation and the margin-modulated
    output of Eq. (8) (tau = 0.5); STE hardening h = [u > 0.5]; linear classifier; LDAM loss
    (margins C / N_k^(1/4), largest margin 0.5) with deferred re-weighting (effective-number class
    weights, beta = 0.9999) for the last 20 % of epochs; AdamW with L2 weight decay. Predictions use
    the hardened rules, so the model is the rule set it reads out."""
    def f(Xtr, ytr, seed):
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        X = torch.tensor(np.concatenate([Xtr, 1 - Xtr], 1), dtype=torch.float32)
        Y = torch.tensor(ytr, dtype=torch.long)
        d0 = X.shape[1]
        Wa = torch.nn.Parameter(torch.randn(d0, n_and) * 0.5 - 1.0)
        Wo = torch.nn.Parameter(torch.randn(d0, n_or) * 0.5 - 1.0)
        lin = torch.nn.Linear(n_and + n_or, 2)
        opt = torch.optim.AdamW([Wa, Wo] + list(lin.parameters()), lr=lr, weight_decay=weight_decay)
        Nk = np.bincount(ytr, minlength=2).astype(float) + 1e-9
        mk = 1.0 / np.sqrt(np.sqrt(Nk))
        mk = torch.tensor(mk * (max_m / mk.max()), dtype=torch.float32)
        eff = (1 - 0.9999 ** Nk) / (1 - 0.9999)
        drw_w = (1 / eff) / (1 / eff).sum() * 2
        drw_w = torch.tensor(drw_w, dtype=torch.float32)
        tau = 0.5

        def unit(eff_in, agg):
            r = eff_in.min(1).values if agg == "min" else eff_in.max(1).values
            mu = eff_in.mean(1)
            marg = r - tau
            u = torch.where(r > tau, tau + mu * marg, r + mu * marg)
            return u.clamp(0.0, 1.0)

        def forward(Z, hard_only=False):
            A = torch.sigmoid(Wa)
            O = torch.sigmoid(Wo)
            ua = unit(1 - (1 - Z[:, :, None]) * A[None], "min")
            uo = unit(Z[:, :, None] * O[None], "max")
            u = torch.cat([ua, uo], 1)
            h = (u > 0.5).float()
            h = u + (h - u).detach()  # straight-through
            return lin(h)

        g = torch.Generator().manual_seed(seed)
        for ep in range(epochs):
            perm = torch.randperm(len(X), generator=g)
            w = drw_w if ep >= drw_frac * epochs else None
            for b0 in range(0, len(X), batch):
                idx = perm[b0:b0 + batch]
                logits = forward(X[idx])
                adj = logits - torch.nn.functional.one_hot(Y[idx], 2).float() * mk[None]
                loss = torch.nn.functional.cross_entropy(adj, Y[idx], weight=w)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            A = torch.sigmoid(Wa) > 0.5
            O = torch.sigmoid(Wo) > 0.5
            wdiff = (lin.weight[1] - lin.weight[0]).abs()
            used = wdiff > 1e-3
            lits = int(A.sum(0)[used[:n_and]].sum() + O.sum(0)[used[n_and:]].sum())

        def pred(Xe):
            with torch.no_grad():
                Z = torch.tensor(np.concatenate([Xe, 1 - Xe], 1), dtype=torch.float32)
                return forward(Z).argmax(1).numpy().astype(int)
        return pred, dict(n_rules=int(used.sum()), n_literals=lits)
    return f


METHODS = {"ripper": fit_ripper, "corels": fit_corels, "brs": fit_brs, "greedyrl": fit_greedyrl,
           "cart3": fit_cart(3), "cart5": fit_cart(5), "drnet": fit_drnet,
           "rlnet5": fit_rlnet(5), "rlnet10": fit_rlnet(10),
           "checklist": fit_checklist(), "loh5": fit_loh(5), "loh64": fit_loh(64),
           "dibrl": fit_dibrl(), "dibrl8": fit_dibrl(n_and=8, n_or=8), "rulenaps-car": fit_rulenaps_car,
           "rulenaps-car-sparse": lambda X, y, s: fit_rulenaps_car(X, y, s, sparse=True)}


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
