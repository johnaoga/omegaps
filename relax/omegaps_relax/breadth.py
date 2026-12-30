"""X8: three rows of Table 2 run end to end -- CNF rules, scoring systems, learned thresholds.

CNF rules. A CNF over items is the complement of a DNF over complemented items:
  AND_t (s_t -> OR_j a_tj x_j)  =  NOT OR_t (s_t AND AND_{j: a_tj} (1 - x_j)),
so a k-clause CNF with 0-1 loss on (X, y) is exactly concept learning with k terms on (1-X, 1-y),
with the same parameters and the same error. Its relaxation is the CL closed form on that data;
`cnf_F` evaluates the CNF closed form directly to check the identity.

Scoring systems. A weighted alpha-gate [sum_j w_j x_j >= alpha], w_j in {0..W}, alpha in {0..A}:
categorical weights and threshold. The score's distribution is a convolution over items (a DP over
0..A with an absorbing top bin, exact for any alpha <= A because weights are >= 0), so F is exact;
`ScoreRelax.round_t1` rounds alpha, then each item, with prefix point masses and suffix DPs.
`ScoreLS`: local search on errors (+ lam * nonzero weights) under a cap on nonzero weights; moves
change one weight to any value together with the best alpha, or swap a weighted item for another.

Learned thresholds. Concept learning whose literals are cuts: per pattern t and feature f, a
categorical choice among {no test, x_f >= c_1..c_K, x_f < c_1..c_K} (training-fold deciles).
P_t(x) = prod_f sum_v pi_tfv [x satisfies v]: exact. `ThreshRelax.round_t1` rounds group by group
in closed form; `ThreshLS` changes one (pattern, feature) choice or one switch per move.
"""
from __future__ import annotations

import time

import numpy as np
import torch


# ============================================================================ CNF
def cnf_F(A, S, X, y):
    """Expected 0-1 errors of a relaxed CNF (A: k x m clause literal probs, S: k switches)."""
    X = torch.as_tensor(X, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    clause = 1 - torch.exp(torch.log1p(-(A[None] * X[:, None, :]).clamp(max=1 - 1e-300)).sum(-1))  # N x k
    P = torch.prod(1 - S[None] + S[None] * clause, 1)
    return float((y * (1 - P) + (1 - y) * P).sum())


def cnf_predict(A, S, X):
    clause = (X.astype(np.int64) @ A.T.astype(np.int64)) > 0
    return np.all(clause | ~S[None, :].astype(bool), 1)


# ============================================================================ scoring systems
class ScoreLS:
    def __init__(self, X, y, W=3, cap=10, lam=0.0, A=None, rng=None):
        self.X = X.astype(np.int64)
        self.y = y.astype(bool)
        self.N, self.m = X.shape
        self.W, self.cap, self.lam = W, cap, lam
        self.A = A if A is not None else W * cap
        self.n1 = int(self.y.sum())
        self.n0 = self.N - self.n1
        self.rng = rng or np.random.default_rng(0)

    def errors(self, w, alpha):
        return int((((self.X @ w) >= alpha) != self.y).sum())

    def obj(self, w, alpha):
        return self.errors(w, alpha) + self.lam * int((w > 0).sum())

    def _best_alpha(self, Sp):
        """Sp: N x c candidate scores. Returns (errors c x (A+1) over alpha in 0..A)."""
        A = self.A
        c = Sp.shape[1]
        Sc = np.minimum(Sp, A + 1)
        idx = (np.arange(c)[None, :] * (A + 2) + Sc).ravel()
        H1 = np.bincount(idx, weights=np.repeat(self.y, c), minlength=c * (A + 2)).reshape(c, A + 2)
        Hall = np.bincount(idx, minlength=c * (A + 2)).reshape(c, A + 2)
        H0 = Hall - H1
        # errors(alpha) = #pos with S < alpha + #neg with S >= alpha
        c1 = np.concatenate([np.zeros((c, 1)), np.cumsum(H1, 1)[:, :A]], 1)  # pos with S < a, a=0..A
        c0 = np.concatenate([np.zeros((c, 1)), np.cumsum(H0, 1)[:, :A]], 1)
        return c1 + (self.n0 - c0)

    def best_alpha(self, w):
        e = self._best_alpha((self.X @ w)[:, None])[0]
        a = int(np.argmin(e))
        return a, int(e[a])

    def best_move(self, w, alpha):
        X, W = self.X, self.W
        S = X @ w
        nnz = int((w > 0).sum())
        cur = self.obj(w, alpha)
        best = (cur, None)
        for v in range(W + 1):
            ok = (w > 0) | (v == 0) | (nnz < self.cap)
            cols = np.flatnonzero(ok & (w != v))
            if not len(cols):
                continue
            Sp = S[:, None] + (v - w[None, cols]) * X[:, cols]
            E = self._best_alpha(Sp)
            dn = int(v > 0) - (w[cols] > 0).astype(int)
            O = E + self.lam * (nnz + dn)[:, None]
            i, a = np.unravel_index(int(np.argmin(O)), O.shape)
            if O[i, a] < best[0] - 1e-9:
                best = (float(O[i, a]), ("set", int(cols[i]), v, int(a)))
        # alpha alone
        a, e = self.best_alpha(w)
        if e + self.lam * nnz < best[0] - 1e-9:
            best = (e + self.lam * nnz, ("alpha", None, None, a))
        uns = np.flatnonzero(w == 0)
        if nnz >= self.cap and uns.size:  # swap a weighted item for an unweighted one (none left: no swap)
            for i in np.flatnonzero(w > 0):
                Si = S - w[i] * X[:, i]
                for v in range(1, W + 1):
                    Sp = Si[:, None] + v * X[:, uns]
                    E = self._best_alpha(Sp) + self.lam * nnz
                    jj, a = np.unravel_index(int(np.argmin(E)), E.shape)
                    if E[jj, a] < best[0] - 1e-9:
                        best = (float(E[jj, a]), ("swap", int(i), (int(uns[jj]), v), int(a)))
        return best

    @staticmethod
    def apply(w, alpha, mv):
        w = w.copy()
        kind, i, v, a = mv
        if kind == "set":
            w[i] = v
        elif kind == "swap":
            w[i] = 0
            w[v[0]] = v[1]
        return w, a

    def descend(self, w, alpha, deadline=None):
        cur = self.obj(w, alpha)
        while not (deadline and time.time() > deadline):
            v, mv = self.best_move(w, alpha)
            if mv is None:
                break
            w, alpha = self.apply(w, alpha, mv)
            assert abs(self.obj(w, alpha) - v) < 1e-6, (self.obj(w, alpha), v, mv)
            cur = v
        return w, alpha, cur

    def random_start(self):
        w = np.zeros(self.m, np.int64)
        idx = self.rng.choice(self.m, size=min(3, self.m, self.cap), replace=False)
        w[idx] = self.rng.integers(1, self.W + 1, size=len(idx))
        return w, self.best_alpha(w)[0]

    def perturb(self, w):
        w = w.copy()
        if getattr(self, "kick", False) and self.rng.random() < 0.5:
            # gate kick (memo F1): toggle 2-5 random items, keeping the rest of the score, or
            # draw a wide random score
            if self.rng.random() < 2 / 3 and (w > 0).any():
                for i in self.rng.choice(self.m, size=min(self.m, int(self.rng.integers(2, 6))), replace=False):
                    if w[i] > 0:
                        w[i] = 0
                    elif (w > 0).sum() < self.cap:
                        w[i] = self.rng.integers(1, self.W + 1)
            else:
                w[:] = 0
                s_ = int(self.rng.integers(1, max(2, min(self.cap, self.m // 2) + 1)))
                idx = self.rng.choice(self.m, size=s_, replace=False)
                w[idx] = self.rng.integers(1, self.W + 1, size=s_)
            return w, self.best_alpha(w)[0]
        sel = np.flatnonzero(w > 0)
        if len(sel) and (len(sel) >= self.cap or self.rng.random() < 0.5):
            w[self.rng.choice(sel)] = 0
        uns = np.flatnonzero(w == 0)
        if len(uns) and (w > 0).sum() < self.cap:
            w[self.rng.choice(uns)] = self.rng.integers(1, self.W + 1)
        return w, self.best_alpha(w)[0]

    def repair(self, w, alpha):
        while (w > 0).sum() > self.cap:
            best = None
            for i in np.flatnonzero(w > 0):
                w2 = w.copy()
                w2[i] = 0
                a, e = self.best_alpha(w2)
                if best is None or e < best[0]:
                    best = (e, w2, a)
            _, w, alpha = best
        return w, alpha

    def run(self, w, alpha, budget):
        t0 = time.time()
        deadline = t0 + budget
        w, alpha = self.repair(w, alpha)
        w, alpha, cur = self.descend(w, alpha, deadline)
        best = (w, alpha, cur)
        trace = [(time.time() - t0, cur)]
        it = 0
        while time.time() < deadline:
            it += 1
            w2, a2 = self.perturb(w)
            w2, a2, v = self.descend(w2, a2, deadline)
            if v <= cur + 1e-9:
                w, alpha, cur = w2, a2, v
                if v < best[2] - 1e-9:
                    best = (w2, a2, v)
                    trace.append((time.time() - t0, v))
        return best[0], best[1], best[2], trace, it


class ScoreRelax:
    """Exact relaxation of a weighted alpha-gate with weights in {0..W}, alpha in {0..A}."""

    def __init__(self, X, y, W=3, A=30, lam=0.0):
        self.X = torch.as_tensor(X, dtype=torch.float64)
        self.y = torch.as_tensor(y, dtype=torch.float64)
        self.N, self.m = X.shape
        self.W, self.A, self.lam = W, A, lam

    def _step(self, q, xj, pj):
        """Convolve the score distribution q (N x A+1, top bin absorbing) with item j."""
        A = self.A
        sh = pj[0] * q
        for v in range(1, self.W + 1):
            s = torch.cat([q.new_zeros(q.shape[0], v), q[:, :A + 1 - v]], 1)
            over = q[:, A + 1 - v:].sum(1)
            s = torch.cat([s[:, :A], (s[:, A] + over)[:, None]], 1)
            sh = sh + pj[v] * s
        return (1 - xj[:, None]) * q + xj[:, None] * sh

    def tail(self, PW):
        q = self.X.new_zeros(self.N, self.A + 1)
        q[:, 0] = 1
        for j in range(self.m):
            q = self._step(q, self.X[:, j], PW[j])
        return torch.flip(torch.cumsum(torch.flip(q, [1]), 1), [1])  # P(S >= a), a = 0..A

    def F(self, PW, PA):
        T = self.tail(PW)
        P = T @ PA
        return (self.y * (1 - P) + (1 - self.y) * P).sum() + self.lam * (1 - PW[:, 0]).sum()

    def fit(self, seed, epochs=500, lr=0.1):
        g = torch.Generator().manual_seed(seed)
        zw = torch.zeros(self.m, self.W + 1, dtype=torch.float64)
        zw[:, 0] = 2.0
        zw += 0.1 * torch.randn(zw.shape, generator=g, dtype=torch.float64)
        za = 0.1 * torch.randn(self.A + 1, generator=g, dtype=torch.float64)
        zw.requires_grad_(True)
        za.requires_grad_(True)
        opt = torch.optim.Adam([zw, za], lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            F = self.F(torch.softmax(zw, 1), torch.softmax(za, 0))
            (F / self.N).backward()
            opt.step()
        with torch.no_grad():
            PW, PA = torch.softmax(zw, 1), torch.softmax(za, 0)
            return PW, PA, float(self.F(PW, PA))

    @torch.no_grad()
    def round_t1(self, PW, PA):
        """Theorem 1 on categorical groups: alpha first, then item by item. Returns
        (w, alpha, F before, F after); asserts F never rises."""
        y, X, A, W = self.y, self.X, self.A, self.W
        T = self.tail(PW)
        f0 = float(self.F(PW, PA))
        lam_rest = self.lam * float((1 - PW[:, 0]).sum())
        Fa = [(y * (1 - T[:, a]) + (1 - y) * T[:, a]).sum().item() + lam_rest for a in range(A + 1)]
        alpha = int(np.argmin(Fa))
        cur = Fa[alpha]
        assert cur <= f0 + 1e-6 * max(1, f0)
        # suffix distributions: Suf[j] = distribution of sum over items >= j
        suf = [None] * (self.m + 1)
        q = X.new_zeros(self.N, A + 1)
        q[:, 0] = 1
        suf[self.m] = q
        for j in range(self.m - 1, -1, -1):
            q = self._step(q, X[:, j], PW[j])
            suf[j] = q
        tails = None
        pre = torch.zeros(self.N, dtype=torch.long)  # capped prefix score of the rounded items
        w = np.zeros(self.m, np.int64)
        nnz_pre = 0
        rest = (1 - PW[:, 0]).clone()
        for j in range(self.m):
            st = torch.flip(torch.cumsum(torch.flip(suf[j + 1], [1]), 1), [1])  # P(Suf >= a)
            rest_after = float(rest[j + 1:].sum())
            best = None
            for v in range(W + 1):
                s = torch.clamp(pre + v * X[:, j].long(), max=A)
                need = alpha - s
                P = torch.where(need <= 0, torch.ones_like(need, dtype=torch.float64),
                                st.gather(1, need.clamp(min=0, max=A)[:, None])[:, 0])
                Fv = float((y * (1 - P) + (1 - y) * P).sum()) + self.lam * (nnz_pre + (v > 0) + rest_after)
                if best is None or Fv < best[0]:
                    best = (Fv, v)
            Fv, v = best
            assert Fv <= cur + 1e-6 * max(1.0, cur), (j, Fv, cur)
            cur = Fv
            w[j] = v
            nnz_pre += int(v > 0)
            pre = torch.clamp(pre + v * X[:, j].long(), max=A)
            suf[j] = None
        del tails
        return w, alpha, f0, cur


# ============================================================================ learned thresholds
def make_cuts(Xraw, K=9):
    """Per feature, the distinct training deciles (at most K), padded by repetition."""
    F = Xraw.shape[1]
    cuts = np.zeros((F, K))
    for f in range(F):
        c = np.unique(np.nanquantile(Xraw[:, f], np.arange(1, K + 1) / (K + 1)))
        c = c[c > np.nanmin(Xraw[:, f])] if len(c) > 1 else c
        if not len(c):
            c = np.array([np.nanmin(Xraw[:, f])])
        cuts[f] = np.concatenate([c, np.repeat(c[-1], K - len(c))])
    return cuts


def sat_tensor(Xraw, cuts):
    """N x F x (2K+1) bool: value 0 = no test, 1..K = x >= c_k, K+1..2K = x < c_k."""
    N, F = Xraw.shape
    K = cuts.shape[1]
    ge = Xraw[:, :, None] >= cuts[None]
    return np.concatenate([np.ones((N, F, 1), bool), ge, ~ge], 2)


class ThreshLS:
    def __init__(self, Z, y, k=5, rng=None):
        self.Z = Z
        self.y = y.astype(bool)
        self.N, self.F, self.V = Z.shape
        self.k = k
        self.rng = rng or np.random.default_rng(0)
        self.fi = np.arange(self.F)

    def covers(self, idx):
        return np.stack([self.Z[:, self.fi, idx[t]].all(1) for t in range(self.k)], 1)  # N x k

    def errors(self, idx, s, Z=None, y=None):
        Z = self.Z if Z is None else Z
        y = self.y if y is None else y.astype(bool)
        cov = np.stack([Z[:, self.fi, idx[t]].all(1) for t in range(self.k)], 1)
        pred = (cov & s[None, :]).any(1)
        return int((pred != y).sum())

    def best_move_t(self, idx, s, t, cov):
        others = (cov & s[None, :])
        others[:, t] = False
        O = others.any(1)
        lit = self.Z[:, self.fi, idx[t]]                      # N x F
        fail = (~lit).sum(1)
        D = (fail[:, None] - (~lit)) == 0                     # N x F: all other tests hold
        newcov = D[:, :, None] & self.Z                       # N x F x V
        pred = O[:, None, None] | newcov
        E = (pred != self.y[:, None, None]).sum(0)            # F x V
        f, v = np.unravel_index(int(np.argmin(E)), E.shape)
        off = int((O != self.y).sum())
        if off < E[f, v]:
            return off, ("off", t, None, None)
        return int(E[f, v]), ("set", t, int(f), int(v))

    def descend(self, idx, s, deadline=None):
        idx, s = idx.copy(), s.copy()
        cur = self.errors(idx, s)
        while True:
            improved = False
            for t in self.rng.permutation(self.k):
                if deadline and time.time() > deadline:
                    return idx, s, cur
                cov = self.covers(idx)
                e, mv = self.best_move_t(idx, s, t, cov)
                if e < cur:
                    if mv[0] == "off":
                        s[t] = False
                    else:
                        idx[t, mv[2]] = mv[3]
                        s[t] = True
                    cur = e
                    assert self.errors(idx, s) == cur
                    improved = True
            if not improved:
                return idx, s, cur

    def proto_pattern(self):
        pos = np.flatnonzero(self.y)
        r = self.rng.choice(pos) if len(pos) else self.rng.integers(self.N)
        row = np.zeros(self.F, np.int64)
        for f in self.rng.choice(self.F, size=min(self.F, int(self.rng.integers(1, 3))), replace=False):
            ok = np.flatnonzero(self.Z[r, f, 1:]) + 1
            row[f] = self.rng.choice(ok)
        return row

    def random_start(self):
        idx = np.stack([self.proto_pattern() for _ in range(self.k)])
        s = self.rng.random(self.k) < 0.5
        return idx, s

    def run(self, idx, s, budget):
        t0 = time.time()
        deadline = t0 + budget
        idx, s, cur = self.descend(idx, s, deadline)
        best = (idx, s, cur)
        trace = [(time.time() - t0, cur)]
        it = 0
        while time.time() < deadline:
            it += 1
            i2, s2 = idx.copy(), s.copy()
            t = int(self.rng.integers(self.k))
            i2[t] = self.proto_pattern()
            s2[t] = True
            i2, s2, v = self.descend(i2, s2, deadline)
            if v <= cur:
                idx, s, cur = i2, s2, v
                if v < best[2]:
                    best = (i2, s2, v)
                    trace.append((time.time() - t0, v))
        return best[0], best[1], best[2], trace, it


class ThreshRelax:
    def __init__(self, Z, y, k=5):
        self.Z = torch.as_tensor(Z, dtype=torch.float64)
        self.y = torch.as_tensor(y, dtype=torch.float64)
        self.N, self.F, self.V = Z.shape
        self.k = k

    def F_(self, PI, S):
        U = torch.einsum("nfv,tfv->ntf", self.Z, PI)          # P(test (t, f) holds)
        P = torch.prod(U, 2)                                   # N x k
        C = 1 - torch.prod(1 - S[None] * P, 1)
        return (self.y * (1 - C) + (1 - self.y) * C).sum()

    def fit(self, seed, Znp, ynp, epochs=1000, lr=0.1):
        g = torch.Generator().manual_seed(seed)
        rng = np.random.default_rng(seed)
        z = torch.full((self.k, self.F, self.V), -3.0, dtype=torch.float64)
        z[:, :, 0] = 3.0
        pos = np.flatnonzero(ynp)
        for t in range(self.k):  # prototype: two random tests that a random positive row passes
            r = rng.choice(pos)
            for f in rng.choice(self.F, size=min(2, self.F), replace=False):
                ok = np.flatnonzero(Znp[r, f, 1:]) + 1
                z[t, f, rng.choice(ok)] = 3.0
        z += 0.05 * torch.randn(z.shape, generator=g, dtype=torch.float64)
        zs = torch.zeros(self.k, dtype=torch.float64)
        z.requires_grad_(True)
        zs.requires_grad_(True)
        opt = torch.optim.Adam([z, zs], lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            Fv = self.F_(torch.softmax(z, 2), torch.sigmoid(zs))
            (Fv / self.N).backward()
            opt.step()
        with torch.no_grad():
            PI, S = torch.softmax(z, 2), torch.sigmoid(zs)
            return PI, S, float(self.F_(PI, S))

    @torch.no_grad()
    def round_t1(self, PI, S):
        PI, S = PI.clone(), S.clone()
        y = self.y
        f0 = cur = float(self.F_(PI, S))

        def loss(C):
            return (y[:, None] * (1 - C) + (1 - y[:, None]) * C).sum(0)

        for t in range(self.k):  # switches
            U = torch.einsum("nfv,tfv->ntf", self.Z, PI)
            P = torch.prod(U, 2)
            Q = torch.prod(torch.cat([1 - S[None, :t] * P[:, :t], 1 - S[None, t + 1:] * P[:, t + 1:]], 1), 1)
            C = torch.stack([1 - Q, 1 - Q * (1 - P[:, t])], 1)
            Fv = loss(C)
            b = int(torch.argmin(Fv))
            assert Fv[b] <= cur + 1e-6 * max(1, cur)
            cur = float(Fv[b])
            S[t] = float(b)
        U = torch.einsum("nfv,tfv->ntf", self.Z, PI)
        for t in range(self.k):
            for f in range(self.F):
                P = torch.prod(U, 2)
                Q = torch.prod(torch.cat([1 - S[None, :t] * P[:, :t], 1 - S[None, t + 1:] * P[:, t + 1:]], 1), 1)
                R = torch.prod(torch.cat([U[:, t, :f], U[:, t, f + 1:]], 1), 1)
                Pv = R[:, None] * self.Z[:, f, :]                     # N x V
                C = 1 - Q[:, None] * (1 - S[t] * Pv)
                Fv = loss(C)
                b = int(torch.argmin(Fv))
                assert Fv[b] <= cur + 1e-6 * max(1, cur), (t, f, float(Fv[b]), cur)
                cur = float(Fv[b])
                PI[t, f] = 0
                PI[t, f, b] = 1
                U[:, t, f] = self.Z[:, f, b]
        idx = PI.argmax(2).numpy().astype(np.int64)
        return idx, S.numpy() > 0.5, f0, cur
