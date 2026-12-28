"""MDL-scored probabilistic rule lists (Aoga et al., DS 2018) and the lifted relaxation (Prop. 4).

A probabilistic rule list has up to K rule slots; slot r has an itemset and a switch, the active
rules are tried in order, the first covering rule fires, else the default rule. Each rule (and the
default) carries the head probability q_r of the positive class.

Score (bits), our reconstruction of the DS 2018 criterion (the paper is not freely available; the
constants below are documented choices; slides: data length of the empty list = n H(p), e.g.
1280 H(0.4) = 1243 bits):
  L(D | M) = sum over active rules and the default of n_r H(n_r^+ / n_r)       (ML heads)
  L(M)     = sum over active rules of  c + |r| log2 m,   c = log2 m + log2 (N + 1)
             (the rule's length, its items, its head as a count in 0..N)
The data cost is the minimum over heads q of the log-loss sum_i -log2 q(y_i), which is linear in
which rule fires: Proposition 4 lifts q into parameters and keeps the relaxation exact.

score         : L(D|M) + L(M) of a discrete list
LocalSearch   : descent + ILS on the refitted score (moves: add / drop / swap an item, switch a
                rule on or off, exchange two rules); every move is scored exactly
greedy        : PRL-greedy: append the candidate itemset that most lowers the length of
                prefix + rule + default; stop when nothing lowers it or K rules are used
branch_bound  : PRL-B&B: best-first over prefixes of candidate itemsets with the paper's bound
                (one more rule costs at least c + log2 m and compresses at best to 0 bits)
lifted_fit    : gradient on F(theta, q) (exact expected log-loss + expected model cost), T1
                rounding of theta at fixed q, refit q
"""
from __future__ import annotations

import heapq
import itertools
import math
import time

import numpy as np
import torch


def hbits(n, p):
    """n H(p / n) in bits, elementwise (0 when n = 0 or the counts are pure)."""
    n = np.asarray(n, dtype=float)
    p = np.asarray(p, dtype=float)
    out = np.zeros(np.broadcast(n, p).shape)
    ok = (n > 0) & (p > 0) & (p < n)
    nn, pp = np.broadcast_to(n, out.shape)[ok], np.broadcast_to(p, out.shape)[ok]
    q = pp / nn
    out[ok] = -nn * (q * np.log2(q) + (1 - q) * np.log2(1 - q))
    return out


class Coder:
    def __init__(self, X, y):
        self.X = X.astype(bool)
        self.y = y.astype(bool)
        self.N, self.m = X.shape
        self.lm = math.log2(max(2, self.m))
        self.c = self.lm + math.log2(self.N + 1)

    def rule_cost(self, size):
        return self.c + size * self.lm

    def covers(self, A):
        """N x K: rule r covers row i (all selected items present)."""
        return ((~self.X).astype(np.int32) @ A.T.astype(np.int32)) == 0

    def score(self, A, S, parts=False):
        Cv = self.covers(A) & S[None, :].astype(bool)
        K = A.shape[0]
        first = np.where(Cv.any(1), Cv.argmax(1), K)
        n = np.bincount(first, minlength=K + 1)
        npos = np.bincount(first, weights=self.y, minlength=K + 1)
        data = float(hbits(n, npos).sum())
        model = float(sum(self.rule_cost(int(A[r].sum())) for r in range(K) if S[r]))
        return (data, model) if parts else data + model


# ============================================================================ local search
class LocalSearch:
    """Descent + ILS on the refitted MDL score. Model: A (K x m bool), S (K bool)."""

    def __init__(self, coder, K, rng, max_items=None):
        self.cd, self.K, self.rng = coder, K, rng
        self.max_items = max_items or coder.m

    def _cand_costs(self, A, S, t, cand, sizes):
        """Score of the list with rule t's cover replaced by each column of cand (N x c), rule t
        active with sizes[c] items."""
        cd, K = self.cd, self.K
        Cv = cd.covers(A) & S[None, :].astype(bool)
        y = cd.y
        before = Cv[:, :t].any(1)
        first_b = np.where(before, Cv[:, :t].argmax(1), K) if t > 0 else np.full(cd.N, K)
        reach = ~before
        after = Cv[:, t + 1:]
        nxt = np.where(after.any(1), t + 1 + after.argmax(1), K) if t + 1 < K else np.full(cd.N, K)
        # fixed part: rules < t
        nb = np.bincount(first_b[before], minlength=K + 1)
        pb = np.bincount(first_b[before], weights=y[before], minlength=K + 1)
        fixed = float(hbits(nb[:t], pb[:t]).sum())
        model_other = sum(cd.rule_cost(int(A[r].sum())) for r in range(K) if S[r] and r != t)
        R = cand & reach[:, None]
        n_t = R.sum(0)
        p_t = (R & y[:, None]).sum(0)
        rest = (~cand) & reach[:, None]  # N x c, rows passed on to later rules
        onehot = np.zeros((cd.N, K + 1), dtype=np.float64)
        onehot[np.arange(cd.N), nxt] = 1.0
        cnt = rest.T.astype(np.float64) @ onehot                      # c x (K+1)
        cpos = rest.T.astype(np.float64) @ (onehot * y[:, None])
        data = fixed + hbits(n_t, p_t) + hbits(cnt, cpos).sum(1)
        return data + model_other + np.array([cd.rule_cost(s) for s in sizes])

    def best_rule_move(self, A, S, t, swaps=True):
        cd = self.cd
        X = cd.X
        a = A[t].astype(bool)
        sel, uns = np.flatnonzero(a), np.flatnonzero(~a)
        moves, covs, sizes = [], [], []
        base_cov = X[:, sel].all(1) if len(sel) else np.ones(cd.N, bool)
        if len(sel) < self.max_items:
            for j in uns:
                moves.append(("add", t, None, j))
                sizes.append(len(sel) + 1)
            covs.append(base_cov[:, None] & X[:, uns])
        for i in sel:
            rest = [s for s in sel if s != i]
            di = X[:, rest].all(1) if rest else np.ones(cd.N, bool)
            moves.append(("drop", t, i, None))
            sizes.append(len(sel) - 1)
            covs.append(di[:, None])
            if swaps:
                for j in uns:
                    moves.append(("swap", t, i, j))
                    sizes.append(len(sel))
                covs.append(di[:, None] & X[:, uns])
        if not moves:
            return None, np.inf
        cand = np.concatenate(covs, 1)
        S2 = S.copy()
        S2[t] = True
        costs = self._cand_costs(A, S2, t, cand, sizes)
        b = int(np.argmin(costs))
        return moves[b], float(costs[b])

    @staticmethod
    def apply(A, S, mv):
        A, S = A.copy(), S.copy()
        kind, t, i, j = mv[:4]
        if kind in ("add", "swap"):
            A[t, j] = 1
        if kind in ("drop", "swap"):
            A[t, i] = 0
        if kind in ("add", "drop", "swap"):
            S[t] = True
        if kind == "toggle":
            S[t] = not S[t]
        if kind == "perm":
            A[[t, i]] = A[[i, t]]
            S[[t, i]] = S[[i, t]]
        return A, S

    def descend(self, A, S, cur, deadline=None, swaps=True, perms=True):
        cd, K = self.cd, self.K
        while True:
            improved = False
            for t in self.rng.permutation(K):
                if deadline and time.time() > deadline:
                    return A, S, cur
                if not S[t]:  # an inactive rule changes nothing; switching it on is a toggle move
                    continue
                mv, v = self.best_rule_move(A, S, t, swaps)
                if mv is not None and v < cur - 1e-9:
                    A, S = self.apply(A, S, mv)
                    cur = v
                    improved = True
            for t in range(K):  # switch a rule on / off
                A2, S2 = self.apply(A, S, ("toggle", t, None, None))
                v = cd.score(A2, S2)
                if v < cur - 1e-9:
                    A, S, cur, improved = A2, S2, v, True
            if perms:
                best = (cur, None)
                for t, u in itertools.combinations(range(K), 2):
                    A2, S2 = self.apply(A, S, ("perm", t, u, None))
                    v = cd.score(A2, S2)
                    if v < best[0] - 1e-9:
                        best = (v, (A2, S2))
                if best[1] is not None:
                    (A, S), cur, improved = best[1], best[0], True
            if not improved:
                return A, S, cur

    def perturb(self, A, S):
        A, S = A.copy(), S.copy()
        cd = self.cd
        t = int(self.rng.integers(self.K))
        A[t] = 0
        if self.rng.random() < 0.75:
            row = cd.X[self.rng.integers(cd.N)]
            pres = np.flatnonzero(row)
            if len(pres):
                A[t, self.rng.choice(pres, size=min(len(pres), int(self.rng.integers(1, 4))), replace=False)] = 1
        else:
            A[t, self.rng.choice(cd.m, size=int(self.rng.integers(1, 4)), replace=False)] = 1
        S[t] = True
        return A, S

    def run(self, A, S, budget, swaps=True, perms=True, ils=True):
        """Returns (A, S, score, trace [(s, score)], iterations)."""
        t0 = time.time()
        deadline = t0 + budget
        cur = self.cd.score(A, S)
        trace = [(0.0, cur)]
        A, S, cur = self.descend(A, S, cur, deadline, swaps, perms)
        best = (A, S, cur)
        trace.append((time.time() - t0, cur))
        it = 0
        while ils and time.time() < deadline:
            it += 1
            A2, S2 = self.perturb(A, S)
            A2, S2, v = self.descend(A2, S2, self.cd.score(A2, S2), deadline, swaps, perms)
            if v <= cur + 1e-9:
                A, S, cur = A2, S2, v
                if v < best[2] - 1e-9:
                    best = (A2, S2, v)
                    trace.append((time.time() - t0, v))
        return best[0], best[1], best[2], trace, it


def random_list(coder, K, rng):
    A = np.zeros((K, coder.m), dtype=np.int64)
    for t in range(K):
        A[t, rng.choice(coder.m, size=int(rng.integers(1, 4)), replace=False)] = 1
    S = rng.random(K) < 0.5
    return A, S


# ============================================================================ greedy / B&B
def mine(X, min_frac=0.1, max_len=3):
    """Itemsets of 1..max_len items with support >= min_frac, one per distinct cover (the
    smallest), as (items tuple, cover bool array)."""
    N, m = X.shape
    Xb = X.astype(bool)
    minsup = max(1, int(math.ceil(min_frac * N)))
    seen = {}
    level = [((j,), Xb[:, j]) for j in range(m) if Xb[:, j].sum() >= minsup]
    out = list(level)
    for _ in range(max_len - 1):
        nxt = []
        for its, cov in level:
            for j in range(its[-1] + 1, m):
                c = cov & Xb[:, j]
                if c.sum() >= minsup:
                    nxt.append((its + (j,), c))
        out += nxt
        level = nxt
    res = []
    for its, cov in sorted(out, key=lambda z: len(z[0])):
        key = np.packbits(cov).tobytes()
        if key not in seen:
            seen[key] = its
            res.append((its, cov))
    return res


def greedy(coder, cands, K):
    y = coder.y
    remaining = np.ones(coder.N, bool)
    rules, cost_prefix = [], 0.0
    cur = float(hbits(coder.N, y.sum()))
    while len(rules) < K and remaining.any():
        best = None
        for its, cov in cands:
            c = cov & remaining
            if not c.any() or its in rules:
                continue
            rem2 = remaining & ~c
            v = (cost_prefix + float(hbits(c.sum(), (c & y).sum())) + coder.rule_cost(len(its))
                 + float(hbits(rem2.sum(), (rem2 & y).sum())))
            if best is None or v < best[0]:
                best = (v, its, c)
        if best is None or best[0] >= cur - 1e-9:
            break
        v, its, c = best
        cost_prefix += float(hbits(c.sum(), (c & y).sum())) + coder.rule_cost(len(its))
        remaining &= ~c
        rules.append(its)
        cur = v
    return rules, cur


def branch_bound(coder, cands, K, time_limit, incumbent=None, max_heap=1_000_000):
    """Best-first search over rule lists of at most K candidate rules, optionally starting from an
    incumbent (rules, cost), e.g. the greedy list. Open nodes keep their remaining rows as packed
    bits; when the queue exceeds max_heap it keeps the best half and the result is no longer
    proved. Returns (rules, cost, proved optimal within the candidates, nodes)."""
    y = coder.y
    N = coder.N
    t0 = time.time()
    min_rule = coder.rule_cost(1)
    best = ([], float(hbits(N, y.sum())))
    if incumbent is not None and incumbent[1] < best[1]:
        best = (list(incumbent[0]), float(incumbent[1]))
    heap = [(0.0, 0, (), np.packbits(np.ones(N, bool)))]  # (prefix cost, tie, rules, remaining bits)
    tie = itertools.count(1)
    nodes = 0
    complete = True
    while heap:
        if time.time() - t0 > time_limit:
            return best[0], best[1], False, nodes
        pc, _, rules, rbits = heapq.heappop(heap)
        if pc + min_rule >= best[1] - 1e-9 or len(rules) >= K:
            continue
        rem = np.unpackbits(rbits, count=N).astype(bool)
        nodes += 1
        seen = set()
        for its, cov in cands:
            c = cov & rem
            if not c.any() or its in rules:
                continue
            key = np.packbits(c).tobytes()
            if key in seen:  # the same remaining cover: keep the first (smallest) itemset
                continue
            seen.add(key)
            pc2 = pc + float(hbits(c.sum(), (c & y).sum())) + coder.rule_cost(len(its))
            rem2 = rem & ~c
            full = pc2 + float(hbits(rem2.sum(), (rem2 & y).sum()))
            r2 = rules + (its,)
            if full < best[1] - 1e-9:
                best = (list(r2), full)
            if len(r2) < K and rem2.any() and pc2 + min_rule < best[1] - 1e-9:
                heapq.heappush(heap, (pc2, next(tie), r2, np.packbits(rem2)))
        if len(heap) > max_heap:
            heap = heapq.nsmallest(max_heap // 2, heap)
            heapq.heapify(heap)
            complete = False
    return best[0], best[1], complete, nodes


def rules_to_model(rules, m, K):
    A = np.zeros((K, m), dtype=np.int64)
    S = np.zeros(K, bool)
    for r, its in enumerate(rules[:K]):
        A[r, list(its)] = 1
        S[r] = True
    return A, S


# ============================================================================ lifted relaxation
def lifted_F(coder, th, q, Xt, yt):
    """F(theta, q) in bits: expected log-loss with heads q (K+1, default last) + expected model cost."""
    A, Ssw = th["A"], th["S"]
    P = torch.exp((1.0 - Xt) @ torch.log1p(-A.clamp(max=1 - 1e-15)).T) * Ssw[None, :]  # N x K
    none = torch.cumprod(torch.cat([torch.ones_like(P[:, :1]), 1.0 - P], 1), 1)
    phi = torch.cat([P * none[:, :-1], none[:, -1:]], 1)  # N x (K+1)
    lq = torch.log2(q.clamp(1e-12, 1 - 1e-12))
    l1q = torch.log2((1 - q).clamp(1e-12, 1 - 1e-12))
    loss = -(phi * (yt[:, None] * lq[None, :] + (1 - yt[:, None]) * l1q[None, :])).sum()
    model = (Ssw * (coder.c + coder.lm * A.sum(1))).sum()
    return loss + model


def lifted_fit(coder, K, seed, epochs=1000, lr=0.1, item_scale=0.3):
    """Adam on logits of (A, S, q); prototype init. Returns theta, q (tensors)."""
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = coder.X.astype(np.float64)
    Xt = torch.as_tensor(X)
    yt = torch.as_tensor(coder.y.astype(np.float64))
    rows = X[rng.choice(coder.N, size=K)]
    A0 = item_scale * torch.as_tensor(rows) + 0.02 * torch.rand((K, coder.m), generator=g, dtype=torch.float64)
    raw = {"A": torch.logit(A0.clamp(1e-4, 1 - 1e-4)),
           "S": torch.logit(0.4 + 0.2 * torch.rand(K, generator=g, dtype=torch.float64)),
           "q": torch.logit(torch.full((K + 1,), float(coder.y.mean()), dtype=torch.float64).clamp(0.05, 0.95))}
    for v in raw.values():
        v.requires_grad_(True)
    opt = torch.optim.Adam(list(raw.values()), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        th = {"A": torch.sigmoid(raw["A"]), "S": torch.sigmoid(raw["S"])}
        F = lifted_F(coder, th, torch.sigmoid(raw["q"]), Xt, yt)
        (F / coder.N).backward()
        opt.step()
    with torch.no_grad():
        th = {"A": torch.sigmoid(raw["A"]), "S": torch.sigmoid(raw["S"])}
        return th, torch.sigmoid(raw["q"]), float(lifted_F(coder, th, torch.sigmoid(raw["q"]), Xt, yt))


@torch.no_grad()
def round_t1_fixed_q(coder, th, q):
    """Theorem 1 at fixed q (F is multilinear in theta): round coordinate by coordinate.
    Returns (A, S, F before, F after rounding) -- the vertex has F(w, q) <= F(theta, q)."""
    Xt = torch.as_tensor(coder.X.astype(np.float64))
    yt = torch.as_tensor(coder.y.astype(np.float64))
    th = {k: v.clone() for k, v in th.items()}
    F = lambda: float(lifted_F(coder, th, q, Xt, yt))  # noqa: E731
    f0 = cur = F()
    for key in ("S", "A"):
        v = th[key].view(-1)
        for i in range(v.numel()):
            if 0 < v[i] < 1:
                v[i] = 0.0
                a = F()
                v[i] = 1.0
                b = F()
                v[i] = 0.0 if a <= b else 1.0
                assert min(a, b) <= cur + 1e-6 * max(1.0, cur)
                cur = min(a, b)
    return th["A"].numpy().round().astype(np.int64), th["S"].numpy().round().astype(bool), f0, cur


class CandLocalSearch(LocalSearch):
    """LocalSearch restricted to a candidate list (audit A9): every active rule is one of the
    mined itemsets the greedy and B&B use, so all three search the same space. A rule move sets
    rule t to the best candidate (exact refitted score over all candidates); toggles and
    permutations as in LocalSearch; a kick sets a random rule to a random candidate."""

    def __init__(self, coder, K, rng, cands):
        super().__init__(coder, K, rng)
        self.items = [tuple(int(j) for j in its) for its, _ in cands]
        self.C = np.stack([cov for _, cov in cands], 1)
        self.sizes = [len(its) for its in self.items]

    def best_rule_move(self, A, S, t, swaps=True):
        S2 = S.copy()
        S2[t] = True
        costs = self._cand_costs(A, S2, t, self.C, self.sizes)
        b = int(np.argmin(costs))
        return ("set", t, b, None), float(costs[b])

    def apply(self, A, S, mv):
        if mv[0] != "set":
            return LocalSearch.apply(A, S, mv)
        A, S = A.copy(), S.copy()
        A[mv[1]] = 0
        A[mv[1], list(self.items[mv[2]])] = 1
        S[mv[1]] = True
        return A, S

    def perturb(self, A, S):
        t = int(self.rng.integers(self.K))
        return self.apply(A, S, ("set", t, int(self.rng.integers(len(self.items))), None))

    def random_list(self):
        A = np.zeros((self.K, self.cd.m), dtype=np.int64)
        for t in range(self.K):
            A[t, list(self.items[int(self.rng.integers(len(self.items)))])] = 1
        return A, self.rng.random(self.K) < 0.5

    def in_cands(self, A, S):
        """Every active rule is a candidate itemset (inactive rules change nothing)."""
        sets = set(self.items)
        return all(tuple(np.flatnonzero(A[r]).tolist()) in sets for r in range(self.K) if S[r])
