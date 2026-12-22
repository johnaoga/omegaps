"""Problem-specific learners for E7 (clustering with a minimum cluster size) and E8 (BMF).

E7. The CP 2019 exactly-one clustering objective has trivial optima (one cluster with the
empty itemset, the others covering nothing). We add the constraint |cover_t| >= s for every
cluster t and handle it with a Lagrangian: for fixed multipliers mu >= 0,
    G_mu(theta) = E[#examples not covered by exactly one cluster] - sum_t mu_t E[|cover_t|]
is still multilinear (E|cover_t| = sum_x P_t(x) exactly), so T1 rounding applies to G_mu.
mu follows projected dual ascent during training. The final model is polished by 1-flip
descent on the constrained discrete objective (violations cost more than any error count).

E8. Boolean matrix factorisation: a block-coordinate polish (all improving flips of one factor's
row memberships at once, then of its column memberships; rows / columns are independent given
the other factors), and the ASSO baseline (Miettinen et al., 2008).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import tasks as T
from . import train as TR


# ====================================================================== E7
def size_penalty_np(spec, s, big):
    def pen(w, X):
        sizes = T.covers(spec, w, X).sum(0)
        return big * float(np.maximum(0, s - sizes).sum())
    return pen


def fit_cc_minsize(spec, X, s, seed=0, epochs=1000, lr=0.1, init="prototype", item_scale=0.3,
                   dual_lr=0.5, mu0=1.0, mu_max=50.0):
    """Lagrangian training of exactly-one clustering with min cluster size s.
    Returns (theta, mu, history of (expected errors, min expected size))."""
    torch.manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float64)
    th0 = spec.init(seed, item_scale=item_scale, X=X, y=None, how=init)
    raw = {k_: torch.logit(v.clamp(1e-4, 1 - 1e-4)).requires_grad_(True) for k_, v in th0.items()}
    opt = torch.optim.Adam(list(raw.values()), lr=lr)
    mu = torch.full((spec.k,), float(mu0), dtype=torch.float64)
    n = X.shape[0]
    hist = []
    for ep in range(epochs):
        opt.zero_grad()
        th = {k_: torch.sigmoid(v) for k_, v in raw.items()}
        P = T.pattern_probs(spec, th, Xt)
        err = (1.0 - T.top_expected(spec, th, P)).sum()
        size = P.sum(0)
        obj = (err - (mu * size).sum() + spec.lam * th["A"].sum()) / n
        obj.backward()
        opt.step()
        with torch.no_grad():
            # projected dual ascent on the (normalised) violation
            mu = (mu + dual_lr * (s - size.detach()) / max(1.0, s)).clamp(0.0, mu_max)
        hist.append((err.item(), size.min().item()))
    with torch.no_grad():
        th = {k_: torch.sigmoid(v).detach().clone() for k_, v in raw.items()}
    return th, mu, hist


def solve_cc_minsize(spec, X, s, seed=0, epochs=1000, lr=0.1, init="prototype", item_scale=0.3,
                     dual_lr=0.5, polish_time=None):
    t0 = time.time()
    th, mu, hist = fit_cc_minsize(spec, X, s, seed=seed, epochs=epochs, lr=lr, init=init,
                                  item_scale=item_scale, dual_lr=dual_lr)
    fit_s = time.time() - t0
    mu_c = mu.clone()
    lin = lambda th_, Xt_: -(mu_c * T.pattern_probs(spec, th_, Xt_).sum(0)).sum()  # noqa: E731
    w, g0, g1 = TR.round_t1(spec, th, X, None, extra=lin, check=True)
    big = float(X.shape[0] + 1)
    pen = size_penalty_np(spec, s, big)
    rounded_loss = T.discrete_loss(spec, w, X, None, pen)
    w2, cur, sweeps = TR.polish_generic(spec, w, X, None, extra=pen, time_limit=polish_time)
    sizes = T.covers(spec, w2, X).sum(0)
    errors = float(T.discrete_errors(spec, w2, X, None).sum())
    # (with spec.lam < 0 the losses above include the description-length reward)
    return dict(fit_s=fit_s, total_s=time.time() - t0, final_mu=mu.tolist(),
                relaxed_errors=hist[-1][0], relaxed_min_size=hist[-1][1],
                G_before_round=g0, G_after_round=g1, rounded_constrained_loss=rounded_loss,
                polished_constrained_loss=cur, polish_sweeps=sweeps, errors=errors,
                feasible=bool((sizes >= s).all()), cluster_sizes=sizes.tolist(),
                n_items=w2["A"].sum(1).tolist()), w2


# ====================================================================== E8
def polish_bmf(w, X, max_sweeps=200, time_limit=None):
    """Block-coordinate descent on BMF reconstruction error. Exact: every accepted block move
    strictly lowers the error. Ends at a 1-flip local optimum."""
    R = w["R"].astype(np.int64).copy()  # k x n
    C = w["C"].astype(np.int64).copy()  # k x d
    Xb = X.astype(bool)
    cnt = R.T @ C  # n x d: #factors covering each cell
    err = int(((cnt > 0) != Xb).sum())
    t0 = time.time()
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        improved = False
        for r in range(R.shape[0]):
            # rows: flip R[r, t]
            sgn = np.where(R[r] == 1, -1, 1)
            new = cnt + sgn[:, None] * C[r][None, :]
            d_row = ((new > 0) != Xb).sum(1) - ((cnt > 0) != Xb).sum(1)
            flip = d_row < 0
            if flip.any():
                R[r, flip] ^= 1
                cnt[flip] = new[flip]
                err += int(d_row[flip].sum())
                improved = True
            # columns: flip C[r, i]
            sgn = np.where(C[r] == 1, -1, 1)
            new = cnt + R[r][:, None] * sgn[None, :]
            d_col = ((new > 0) != Xb).sum(0) - ((cnt > 0) != Xb).sum(0)
            flip = d_col < 0
            if flip.any():
                C[r, flip] ^= 1
                cnt[:, flip] = new[:, flip]
                err += int(d_col[flip].sum())
                improved = True
        if not improved or (time_limit and time.time() - t0 > time_limit):
            break
    return {"R": R, "C": C}, float(err), sweeps


def asso(X, k, tau, w_pos=1.0, w_neg=1.0):
    """ASSO (Miettinen et al. 2008): candidate basis vectors are the rows of the thresholded
    association-confidence matrix; k greedy rounds pick the (basis, usage) pair with the best
    cover gain. Returns R (k x n) and C (k x d)."""
    Xf = X.astype(np.float64)
    n, d = X.shape
    supp = Xf.sum(0)
    co = Xf.T @ Xf  # d x d
    conf = np.divide(co, supp[:, None], out=np.zeros_like(co), where=supp[:, None] > 0)
    cand = (conf >= tau).astype(np.float64)  # d candidates (rows), each a d-vector
    covered = np.zeros((n, d), dtype=bool)
    R = np.zeros((k, n), dtype=np.int64)
    C = np.zeros((k, d), dtype=np.int64)
    for r in range(k):
        # gain of using candidate b on row t: newly covered ones minus newly covered zeros
        pos_new = (Xf * (~covered)) @ cand.T          # n x d_cand
        neg_new = ((1.0 - Xf) * (~covered)) @ cand.T  # n x d_cand
        gain = w_pos * pos_new - w_neg * neg_new
        tot = np.maximum(gain, 0.0).sum(0)
        b = int(np.argmax(tot))
        if tot[b] <= 0:
            break
        use = gain[:, b] > 0
        R[r, use] = 1
        C[r] = cand[b].astype(np.int64)
        covered |= use[:, None] & (C[r][None, :] == 1)
    return R, C


def asso_best(X, k, taus=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    best = None
    for tau in taus:
        R, C = asso(X, k, tau)
        err = int((((R.T @ C) > 0) != X.astype(bool)).sum())
        if best is None or err < best[0]:
            best = (err, tau, R, C)
    return best


def _bmf_F_rows(R, C, Xb):
    """Expected errors per row (n) and per column (d) for real-valued R (k x n), C (k x d)."""
    prod = np.prod(1.0 - R[:, :, None] * C[:, None, :], axis=0)  # n x d = P(cell = 0)
    e = np.where(Xb, prod, 1.0 - prod)
    return e


def round_t1_bmf(th, X):
    """Sequential T1 rounding for BMF, one block at a time. F = sum over cells; given C, the
    cells of row t depend only on R[:, t], so all R[r, :] are rounded at once (same for C[r, :]
    given R). Each coordinate goes to the better endpoint, so F never increases (asserted)."""
    R = th["R"].detach().cpu().numpy().astype(np.float64).copy()
    C = th["C"].detach().cpu().numpy().astype(np.float64).copy()
    Xb = X.astype(bool)
    F0 = cur = _bmf_F_rows(R, C, Xb).sum()
    for r in range(R.shape[0]):
        for which in ("R", "C"):
            M_ = R if which == "R" else C
            saved = M_[r].copy()
            M_[r] = 0.0
            e0 = _bmf_F_rows(R, C, Xb)
            M_[r] = 1.0
            e1 = _bmf_F_rows(R, C, Xb)
            ax = 1 if which == "R" else 0
            f0, f1 = e0.sum(ax), e1.sum(ax)
            M_[r] = np.where(f0 <= f1, 0.0, 1.0)
            new = _bmf_F_rows(R, C, Xb).sum()
            assert new <= cur + 1e-7 * max(1.0, cur), (which, r, new, cur)
            cur = new
            del saved
    return {"R": R.astype(np.int64), "C": C.astype(np.int64)}, float(F0), float(cur)
