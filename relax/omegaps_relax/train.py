"""Training (projected Adam on the box), T1 rounding and 1-flip polish."""
from __future__ import annotations

import time

import numpy as np
import torch

from . import relax as R
from . import tasks as T


def _entropy(th):
    h = 0.0
    for k_, v in th.items():
        if k_ == "alpha":
            p = torch.softmax(v, 1)
            h = h - (p * torch.log(p.clamp_min(1e-12))).sum()
        else:
            p = v.clamp(1e-9, 1 - 1e-9)
            h = h - (p * torch.log(p) + (1 - p) * torch.log(1 - p)).sum()
    return h


def fit(spec, X, y, method="exact", seed=0, epochs=600, lr=0.05, tau0=2.0, tau1=50.0,
        tol=1e-7, patience=60, extra=None, log_every=0, param="box", entropy0=0.0,
        init="uniform", item_scale=0.15, alpha_init="one"):
    """Minimise the mean relaxed error of `method` with Adam.

    param="box"   : binary parameters live in [0,1], projected after each step.
    param="logit" : theta = sigmoid(z); Adam on z (slower saturation at vertices).
    entropy0 > 0  : deterministic annealing, objective - gamma_t * H(theta) per example,
                    gamma_t decays linearly from entropy0 to 0, so the last epochs minimise
                    F itself and T1/T2 apply to the result. Early stopping is then off.
    alpha logits are always free. Returns (theta, history of the method's relaxed objective).
    """
    torch.manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float64)
    yt = None if y is None else torch.as_tensor(y, dtype=torch.float64)
    th0 = spec.init(seed, item_scale=item_scale, X=X, y=y, how=init, alpha_init=alpha_init)
    if param == "logit":
        raw = {k_: (v if k_ == "alpha" else torch.logit(v.clamp(1e-4, 1 - 1e-4))) for k_, v in th0.items()}
    else:
        raw = th0
    for v in raw.values():
        v.requires_grad_(True)
    view = (lambda r: {k_: (v if k_ == "alpha" else torch.sigmoid(v)) for k_, v in r.items()}) \
        if param == "logit" else (lambda r: r)
    opt = torch.optim.Adam(list(raw.values()), lr=lr)
    n = Xt.shape[0] if spec.task != "bmf" else Xt.numel()
    hist, best, stall = [], float("inf"), 0
    for ep in range(epochs):
        frac = ep / max(1, epochs - 1)
        tau = tau0 * (tau1 / tau0) ** frac
        gamma = entropy0 * max(0.0, 1.0 - frac / 0.8)  # zero over the last 20% of epochs
        opt.zero_grad()
        th = view(raw)
        # "hybrid": the smoother weighted-threshold surrogate for the first 70% of epochs,
        # then the exact expectation on the same theta (so T1/T2 apply to the result).
        m_ep = method
        if method == "hybrid":
            m_ep = "wthresh" if frac < 0.7 else "exact"
        err = R.relaxed_errors(m_ep, spec, th, Xt, yt, tau=tau) if m_ep != "exact" else \
            T.expected_errors(spec, th, Xt, yt)
        obj = err.sum()
        if spec.lam:
            key = "A" if spec.task != "bmf" else "C"
            obj = obj + spec.lam * th[key].sum()
        if extra is not None:
            obj = obj + extra(th, Xt)
        total = obj / n
        if gamma > 0:
            total = total - gamma * _entropy(th) / n
        total.backward()
        opt.step()
        if param == "box":
            with torch.no_grad():
                for k_, v in raw.items():
                    if k_ != "alpha":
                        v.clamp_(0.0, 1.0)
        val = obj.item()
        hist.append(val)
        if log_every and ep % log_every == 0:
            print(f"  ep {ep:4d} obj {val:.4f} gamma {gamma:.4f}")
        if val < best - tol:
            best, stall = val, 0
        else:
            stall += 1
            if stall >= patience and method not in ("wthresh", "hybrid", "ste") and entropy0 == 0:
                break
    with torch.no_grad():
        final = view(raw)
    return {k_: v.detach().clone() for k_, v in final.items()}, hist


@torch.no_grad()
def round_t1(spec, th, X, y, extra=None, check=True):
    """T1(a): sequential rounding; never increases F. Returns (w, F_before, F_after)."""
    Xt = torch.as_tensor(X, dtype=torch.float64)
    yt = None if y is None else torch.as_tensor(y, dtype=torch.float64)
    th = {k_: v.clone() for k_, v in th.items()}
    F = lambda: T.expected_loss(spec, th, Xt, yt, extra).item()
    f0 = cur = F()
    if spec.soft:
        # alpha > (largest #items in a row) + 1 never covers anything: same F as maxc + 1
        a_max = min(spec.M, int(np.asarray(X).sum(1).max()) + 1)
        for t in range(spec.k):
            best_a, best_f = None, None
            for a in range(a_max + 1):
                row = torch.full((spec.M + 1,), -60.0, dtype=torch.float64)
                row[a] = 60.0
                th["alpha"][t] = row
                f = F()
                if best_f is None or f < best_f:
                    best_a, best_f = a, f
            row = torch.full((spec.M + 1,), -60.0, dtype=torch.float64)
            row[best_a] = 60.0
            th["alpha"][t] = row
            if check:
                assert best_f <= cur + 1e-7 * max(1.0, abs(cur)), (best_f, cur)
            cur = best_f
    for key in T.BINARY_KEYS[spec.task]:
        v = th[key].view(-1)
        frac = torch.nonzero((v > 0) & (v < 1)).view(-1).tolist()
        for i in frac:
            v[i] = 0.0
            f0_ = F()
            v[i] = 1.0
            f1_ = F()
            if f0_ <= f1_:
                v[i] = 0.0
                new = f0_
            else:
                new = f1_
            if check:
                assert new <= cur + 1e-7 * max(1.0, abs(cur)), (key, i, new, cur)
            cur = new
    return T.to_discrete(th), f0, cur


def _errors_with_candidates(spec, w, Cv, t, cand, y):
    """Errors for every candidate cover column of pattern t (cand: N x c bool), others fixed."""
    task = spec.task
    if task == "cc":
        others = Cv.sum(1) - Cv[:, t]
        return (~((others[:, None] + cand) == 1)).sum(0)
    yy = (y == 1)[:, None]
    if task == "cl":
        S = w["S"] == 1
        mask = S.copy()
        mask[t] = False
        others = (Cv & mask[None, :]).any(1)
        pred = others[:, None] | (cand & bool(S[t]))
        return (pred != yy).sum(0)
    if task == "rl":
        k = Cv.shape[1]
        L = w["L"] == 1
        n = len(Cv)
        before = Cv[:, :t]
        has_b = before.any(1) if t > 0 else np.zeros(n, bool)
        lb = L[before.argmax(1)] if t > 0 else np.zeros(n, bool)
        after = Cv[:, t + 1:]
        if after.shape[1]:
            has_a = after.any(1)
            la = np.where(has_a, L[t + 1 + after.argmax(1)], L[k])
        else:
            la = np.full(n, L[k])
        pred = np.where(has_b[:, None], lb[:, None], np.where(cand, L[t], la[:, None]))
        return (pred != yy).sum(0)
    if task == "pdt":
        L = w["L"] == 1
        leaves = []
        for forced in (True, False):
            node = np.zeros(len(Cv), dtype=np.int64)
            leaf = np.zeros(len(Cv), dtype=np.int64)
            for _ in range(spec.depth):
                val = Cv[np.arange(len(Cv)), node]
                val = np.where(node == t, forced, val)
                right = (~val).astype(np.int64)
                leaf = 2 * leaf + right
                node = 2 * node + 1 + right
            leaves.append(leaf)
        pred = np.where(cand, L[leaves[0]][:, None], L[leaves[1]][:, None])
        return (pred != yy).sum(0)
    raise ValueError(task)


def polish(spec, w, X, y, extra=None, max_sweeps=200, time_limit=None):
    """1-flip descent on the exact discrete loss, vectorised per pattern (best improving flip
    of each pattern, then the top-layer bits). Stops at a 1-flip local optimum (T2) unless
    the time limit is hit. Falls back to `polish_generic` for BMF or extra terms."""
    if spec.task == "bmf" or extra is not None:
        return polish_generic(spec, w, X, y, extra, max_sweeps, time_limit)
    w = {k_: v.copy() for k_, v in w.items()}
    Xf = X.astype(np.float32)
    Xb = X.astype(bool)
    cur = T.discrete_loss(spec, w, X, y)
    t0 = time.time()
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        improved = False
        for t in range(spec.k):
            Cv = T.covers(spec, w, X)
            a_t = w["A"][t].astype(bool)
            if not spec.soft:
                miss = ((1.0 - Xf) @ a_t.astype(np.float32)).round().astype(np.int64)
                delta = np.where(a_t, -1, 1)[None, :] * (~Xb)  # change of #missing per flip
                cand = (miss[:, None] + delta) == 0
            else:
                cnt = (Xf @ a_t.astype(np.float32)).round().astype(np.int64)
                delta = np.where(a_t, -1, 1)[None, :] * Xb
                cand = (cnt[:, None] + delta) >= w["alpha"][t]
            errs = _errors_with_candidates(spec, w, Cv, t, cand, y).astype(float)
            if spec.lam:
                errs = errs + spec.lam * (w["A"].sum() + np.where(a_t, -1, 1))
            j = int(np.argmin(errs))
            if errs[j] < cur - 1e-9:
                w["A"][t, j] ^= 1
                cur, improved = float(errs[j]), True
            if spec.soft:
                Cv = T.covers(spec, w, X)
                cnt = (Xf @ w["A"][t].astype(np.float32)).round().astype(np.int64)
                opts = [a for a in (w["alpha"][t] - 1, w["alpha"][t] + 1) if 0 <= a <= spec.M]
                if opts:
                    cand = np.stack([cnt >= a for a in opts], 1)
                    errs = _errors_with_candidates(spec, w, Cv, t, cand, y).astype(float)
                    if spec.lam:
                        errs = errs + spec.lam * w["A"].sum()
                    j = int(np.argmin(errs))
                    if errs[j] < cur - 1e-9:
                        w["alpha"][t] = opts[j]
                        cur, improved = float(errs[j]), True
                # joint move: add an item and raise alpha, or drop an item and lower alpha
                # (a 2-flip that keeps the gate's slack; single flips cannot make it)
                Cv = T.covers(spec, w, X)
                a_t = w["A"][t].astype(bool)
                cnt = (Xf @ a_t.astype(np.float32)).round().astype(np.int64)
                sgn = np.where(a_t, -1, 1)
                new_alpha = w["alpha"][t] + sgn
                ok = (new_alpha >= 0) & (new_alpha <= spec.M)
                if ok.any():
                    cand = (cnt[:, None] + sgn[None, :] * Xb) >= new_alpha[None, :]
                    errs = _errors_with_candidates(spec, w, Cv, t, cand, y).astype(float)
                    if spec.lam:
                        errs = errs + spec.lam * (w["A"].sum() + sgn)
                    errs[~ok] = np.inf
                    j = int(np.argmin(errs))
                    if errs[j] < cur - 1e-9:
                        w["A"][t, j] ^= 1
                        w["alpha"][t] = new_alpha[j]
                        cur, improved = float(errs[j]), True
        for key in T.BINARY_KEYS[spec.task]:
            if key == "A":
                continue
            flat = w[key].reshape(-1)
            for i in range(flat.size):
                flat[i] ^= 1
                new = T.discrete_loss(spec, w, X, y)
                if new < cur - 1e-9:
                    cur, improved = new, True
                else:
                    flat[i] ^= 1
        if not improved or (time_limit and time.time() - t0 > time_limit):
            break
    return w, cur, sweeps


def polish_generic(spec, w, X, y, extra=None, max_sweeps=50, time_limit=None):
    """1-flip descent on the exact discrete loss (first improvement). Ends at a 1-flip
    local optimum (T2). alpha moves by +-1."""
    w = {k_: v.copy() for k_, v in w.items()}
    cur = T.discrete_loss(spec, w, X, y, extra)
    t0 = time.time()
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        improved = False
        for key in T.BINARY_KEYS[spec.task]:
            flat = w[key].reshape(-1)
            for i in range(flat.size):
                flat[i] ^= 1
                new = T.discrete_loss(spec, w, X, y, extra)
                if new < cur - 1e-9:
                    cur, improved = new, True
                else:
                    flat[i] ^= 1
        if spec.soft:
            for t in range(spec.k):
                for step in (-1, 1):
                    a = w["alpha"][t] + step
                    if 0 <= a <= spec.M:
                        w["alpha"][t] = a
                        new = T.discrete_loss(spec, w, X, y, extra)
                        if new < cur - 1e-9:
                            cur, improved = new, True
                        else:
                            w["alpha"][t] = a - step
        if not improved or (time_limit and time.time() - t0 > time_limit):
            break
    return w, cur, sweeps


def is_one_flip_optimal(spec, w, X, y, extra=None):
    cur = T.discrete_loss(spec, w, X, y, extra)
    for key in T.BINARY_KEYS[spec.task]:
        flat = w[key].reshape(-1)
        for i in range(flat.size):
            flat[i] ^= 1
            new = T.discrete_loss(spec, w, X, y, extra)
            flat[i] ^= 1
            if new < cur - 1e-9:
                return False
    return True
