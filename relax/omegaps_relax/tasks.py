"""Closed-form expected outputs (T3) and discrete evaluators for the five CP 2019 tasks.

Parameters are dicts of arrays. Binary parameters (item selections, selectors, labels,
BMF memberships) are probabilities in [0, 1] for the relaxation and 0/1 ints for the
discrete model. An alpha-gate pattern adds an integer threshold per pattern, relaxed as a
categorical distribution over {0, ..., M} (key ``alpha``: k x (M+1) logits; softmax gives pi).

Semantics follow omegaps exactly:
  itemset pattern t covers x  iff  every selected item is present;
  alpha pattern t covers x    iff  #selected items present >= alpha_t (alpha = 0: always);
  CL : output = OR_t (S_t AND cover_t)
  RL : first covering rule decides; label L_r, default label L_k
  PDT: complete tree of depth D in heap order, left = test matches, leaf labels L
  CC : output = exactly one cluster covers x; target 1 for every example
  BMF: cell (t, i) = OR_r (R_rt AND C_ri), target = D[t, i]

Every expected quantity is exact (no independence approximation): see Appendix B (T3).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

BINARY_KEYS = {"cl": ("A", "S"), "rl": ("A", "L"), "pdt": ("A", "L"), "cc": ("A",), "bmf": ("R", "C")}


def leaf_path(depth: int, leaf: int):
    """omegaps' ``pattern_decision_tree::leaf_path``: [(internal node, goes_left)]."""
    node, out = 0, []
    for level in range(depth):
        right = (leaf >> (depth - 1 - level)) & 1
        out.append((node, not right))
        node = 2 * node + 1 + right
    return out


class Spec:
    """A circuit architecture: task, sizes and options."""

    def __init__(self, task: str, m: int, k: int = 5, depth: int | None = None, soft: bool = False,
                 M: int | None = None, n_rows: int | None = None, lam: float = 0.0):
        assert task in BINARY_KEYS
        self.task, self.m, self.soft, self.lam = task, m, soft, lam
        if task == "pdt":
            self.depth = depth if depth is not None else _depth_for_k(k)
            self.k = (1 << self.depth) - 1
        else:
            self.depth, self.k = None, k
        self.M = (M if M is not None else m) if soft else None
        self.n_rows = n_rows
        if soft and task == "bmf":
            raise ValueError("no alpha-gates for BMF")

    # ------------------------------------------------------------------ shapes
    def shapes(self):
        k, m = self.k, self.m
        if self.task == "cl":
            s = {"A": (k, m), "S": (k,)}
        elif self.task == "rl":
            s = {"A": (k, m), "L": (k + 1,)}
        elif self.task == "pdt":
            s = {"A": (k, m), "L": (1 << self.depth,)}
        elif self.task == "cc":
            s = {"A": (k, m)}
        else:
            s = {"R": (k, self.n_rows), "C": (k, m)}
        if self.soft:
            s["alpha"] = (k, self.M + 1)
        return s

    def n_binary(self):
        return sum(int(np.prod(v)) for kk, v in self.shapes().items() if kk != "alpha")

    def init(self, seed: int, item_scale: float = 0.15, dtype=torch.float64, X=None, y=None,
             how: str = "uniform", alpha_init: str = "one"):
        """Random start. Selectors/labels near 1/2, alpha near 1. Items:
        how="uniform"   : U(0, item_scale) -- patterns start very general;
        how="prototype" : pattern t starts as a soft copy of a random example (a positive one
                          for CL/RL), A_t = item_scale * x_e + U(0, 0.02): it covers examples
                          similar to x_e and can specialise or generalise from there."""
        g = torch.Generator().manual_seed(seed)
        th = {}
        for key, shp in self.shapes().items():
            if key == "A" and how == "prototype" and X is not None:
                rs = np.random.default_rng(seed)
                pool = np.flatnonzero(y == 1) if (y is not None and self.task in ("cl", "rl")
                                                 and (y == 1).any()) else np.arange(len(X))
                rows = X[rs.choice(pool, size=shp[0], replace=len(pool) < shp[0])].astype(float)
                th[key] = torch.as_tensor(item_scale * rows, dtype=dtype) + \
                    0.02 * torch.rand(shp, generator=g, dtype=dtype)
            elif key in ("A",):
                th[key] = item_scale * torch.rand(shp, generator=g, dtype=dtype)
            elif key in ("R", "C"):
                th[key] = 0.3 + 0.4 * torch.rand(shp, generator=g, dtype=dtype)
            elif key == "alpha":
                logits = 0.1 * torch.randn(shp, generator=g, dtype=dtype)
                if alpha_init == "one":      # alpha near 1 (an OR of the selected items)
                    logits[:, 1] += 2.0
                elif alpha_init == "mid":    # alpha near half the expected #selected items present
                    mid = max(1, int(round(0.25 * item_scale * self.m)))
                    logits[:, min(mid, self.M)] += 2.0
                elif alpha_init != "flat":   # "flat": uniform over 0..M
                    raise ValueError(alpha_init)
                th[key] = logits
            else:
                th[key] = 0.4 + 0.2 * torch.rand(shp, generator=g, dtype=dtype)
        return th


def _depth_for_k(k):
    d = 0
    while (1 << d) - 1 < k:
        d += 1
    return d


# ====================================================================== expectation
def pattern_probs(spec: Spec, th, X):
    """P(pattern t covers x) for every example: an N x k tensor (exact)."""
    A = th["A"]
    if not spec.soft:
        # prod_j (1 - A_tj (1 - x_j)) = exp((1 - x) . log(1 - A_t)) for binary x: one matmul.
        # A is clamped 1e-15 below 1 so the log stays finite (changes F by < 1e-12 per example).
        logq = torch.log1p(-A.clamp(max=1.0 - 1e-15))
        return torch.exp((1.0 - X) @ logq.T)
    # alpha-gate: S_t = sum_j W_tj x_j  ~ Poisson-binomial; P(S_t >= a) for a = 0..M
    if PB_METHOD == "dft" or (PB_METHOD == "auto" and spec.m * (spec.M + 2) > 400):
        return _alpha_probs_dft(spec, th, X)
    N, M = X.shape[0], spec.M
    p = X[:, None, :] * A[None, :, :]  # N x k x m
    q = torch.zeros(N, spec.k, M + 2, dtype=A.dtype)
    q[:, :, 0] = 1.0  # bucket M+1 absorbs ">= M+1"
    for j in range(spec.m):
        pj = p[:, :, j:j + 1]
        shifted = torch.cat([torch.zeros_like(q[:, :, :1]), q[:, :, :-1]], dim=2)
        shifted[:, :, -1] = shifted[:, :, -1] + q[:, :, -1]  # stay absorbed
        q = q * (1 - pj) + shifted * pj
    tail = torch.flip(torch.cumsum(torch.flip(q, [2]), 2), [2])[:, :, : M + 1]  # P(S >= a)
    pi = torch.softmax(th["alpha"], dim=1)  # k x (M+1)
    return (tail * pi[None]).sum(2)


PB_METHOD = "auto"  # "dp" (item-by-item recursion), "dft" (characteristic function), "auto"


def _alpha_probs_dft(spec: Spec, th, X):
    """Exact P(count_t(x) >= alpha_t) via the characteristic function of the Poisson binomial.

    For binary x, count_t(x) = sum_j W_tj x_j with W_tj ~ Bernoulli(A_tj), so for every
    K-th root of unity w^s:  E[w^(s count)] = prod_{j: x_j=1} (1 - A_tj + A_tj w^s)
                                          = exp( x . log(1 - A_t + A_t w^s) ),
    i.e. K complex matmuls N x m x k instead of an m-step recursion. An inverse DFT gives the
    exact pmf as long as K exceeds the largest possible count (max row sum of X). K is odd, so
    1 - A + A w^s never vanishes on [0,1] (|.| >= sin(pi / 2K)) and the logs stay finite.
    """
    N, M, k = X.shape[0], spec.M, spec.k
    maxc = int(X.sum(1).max().item()) if N else 0
    K = maxc + 1 + ((maxc + 1) % 2 == 0)  # odd, > maxc
    A = th["A"]
    s = torch.arange(K, dtype=A.dtype)
    omega = torch.polar(torch.ones_like(s), -2 * torch.pi * s / K)  # K (so ifft inverts)
    A_c = A.to(torch.complex128)
    L = torch.log(1 - A_c[None] + A_c[None] * omega[:, None, None])  # K x k x m
    Z = torch.exp(torch.einsum("nm,skm->nks", X.to(torch.complex128), L))  # N x k x K
    pmf = torch.fft.ifft(Z, dim=2).real  # pmf[c] = P(count = c), c = 0..K-1
    # P(count >= a) for a = 0..M (zero beyond maxc)
    tail = torch.flip(torch.cumsum(torch.flip(pmf, [2]), 2), [2])
    if M + 1 <= K:
        tail = tail[:, :, : M + 1]
    else:
        tail = torch.cat([tail, torch.zeros(N, k, M + 1 - K, dtype=tail.dtype)], 2)
    pi = torch.softmax(th["alpha"], dim=1)
    return (tail * pi[None]).sum(2)


def top_expected(spec: Spec, th, P):
    """Exact P(output = 1) from independent pattern events P (N x k)."""
    t = spec.task
    if t == "cl":
        return 1.0 - torch.prod(1.0 - th["S"][None, :] * P, dim=1)
    if t == "rl":
        none_before = torch.cumprod(torch.cat([torch.ones_like(P[:, :1]), 1.0 - P], 1), 1)
        fire = P * none_before[:, :-1]
        default = none_before[:, -1]
        L = th["L"]
        return fire @ L[:-1] + default * L[-1]
    if t == "pdt":
        out = 0.0
        for leaf in range(1 << spec.depth):
            pr = torch.ones_like(P[:, 0])
            for node, left in leaf_path(spec.depth, leaf):
                pr = pr * (P[:, node] if left else 1.0 - P[:, node])
            out = out + pr * th["L"][leaf]
        return out
    if t == "cc":
        Q = 1.0 - P
        k = P.shape[1]
        pre = torch.cumprod(torch.cat([torch.ones_like(Q[:, :1]), Q], 1), 1)[:, :k]
        suf = torch.flip(torch.cumprod(torch.cat([torch.ones_like(Q[:, :1]), torch.flip(Q, [1])], 1), 1), [1])[:, 1:]
        return (P * pre * suf).sum(1)  # P(exactly one)
    raise ValueError(t)


def expected_errors(spec: Spec, th, X, y):
    """Vector of expected 0-1 errors per example (or per matrix cell for BMF)."""
    if spec.task == "bmf":
        R, C = th["R"], th["C"]  # k x n, k x m
        prod = torch.prod(1.0 - R[:, :, None] * C[:, None, :], dim=0)  # n x m
        p1 = 1.0 - prod
        return torch.where(X > 0.5, 1.0 - p1, p1)
    P = pattern_probs(spec, th, X)
    out = top_expected(spec, th, P)
    target = torch.ones_like(out) if spec.task == "cc" else y
    return torch.where(target > 0.5, 1.0 - out, out)


def expected_loss(spec: Spec, th, X, y, extra=None):
    """F(theta) = E[L(W)] for L = #errors + lam * #selected items (+ linear extra terms)."""
    F = expected_errors(spec, th, X, y).sum()
    if spec.lam:
        key = "A" if spec.task != "bmf" else "C"
        F = F + spec.lam * th[key].sum()
    if extra is not None:
        F = F + extra(th, X)
    return F


# ====================================================================== discrete
def covers(spec: Spec, w, X):
    """Boolean N x k matrix: does pattern t cover example x."""
    A = w["A"].astype(np.float32)
    Xf = X.astype(np.float32)
    if not spec.soft:
        return ((1.0 - Xf) @ A.T) < 0.5  # no selected item missing (exact for counts < 2^24)
    return (Xf @ A.T) >= w["alpha"][None, :] - 0.5


def top_discrete(spec: Spec, w, Cv):
    t = spec.task
    if t == "cl":
        return (Cv & (w["S"][None, :] == 1)).any(1)
    if t == "rl":
        k = Cv.shape[1]
        first = np.where(Cv.any(1), Cv.argmax(1), k)
        return w["L"][first] == 1
    if t == "pdt":
        node = np.zeros(Cv.shape[0], dtype=np.int64)
        leaf = np.zeros(Cv.shape[0], dtype=np.int64)
        for _ in range(spec.depth):
            right = ~Cv[np.arange(len(node)), node]
            leaf = 2 * leaf + right
            node = 2 * node + 1 + right
        return w["L"][leaf] == 1
    if t == "cc":
        return Cv.sum(1) == 1
    raise ValueError(t)


def discrete_errors(spec: Spec, w, X, y):
    if spec.task == "bmf":
        rec = (w["R"].T.astype(np.int32) @ w["C"].astype(np.int32)) > 0
        return rec != (X == 1)
    out = top_discrete(spec, w, covers(spec, w, X))
    target = np.ones(len(out), bool) if spec.task == "cc" else (y == 1)
    return out != target


def discrete_loss(spec: Spec, w, X, y, extra=None):
    L = float(discrete_errors(spec, w, X, y).sum())
    if spec.lam:
        key = "A" if spec.task != "bmf" else "C"
        L += spec.lam * float(w[key].sum())
    if extra is not None:
        L += extra(w, X)
    return L


def to_discrete(th):
    """Vertex of a theta that is already integral (alpha: argmax of the distribution)."""
    w = {}
    for k_, v in th.items():
        a = v.detach().cpu().numpy()
        w[k_] = a.argmax(1).astype(np.int64) if k_ == "alpha" else (a > 0.5).astype(np.int64)
    return w


def from_discrete(w, spec: Spec, dtype=torch.float64):
    th = {}
    for k_, v in w.items():
        if k_ == "alpha":
            logits = torch.full((len(v), spec.M + 1), -60.0, dtype=dtype)
            logits[torch.arange(len(v)), torch.as_tensor(v)] = 60.0
            th[k_] = logits
        else:
            th[k_] = torch.as_tensor(v, dtype=dtype)
    return th


# ====================================================================== brute force (tests)
def brute_force_expectation(spec: Spec, th, X, y):
    """E[L(W)] by enumerating every vertex (tiny instances only). alpha is enumerated too."""
    keys = [k_ for k_ in spec.shapes() if k_ != "alpha"]
    flat = [th[k_].detach().numpy().ravel() for k_ in keys]
    sizes = [len(f) for f in flat]
    p = np.concatenate(flat)
    d = len(p)
    assert d <= 18, "too many parameters to enumerate"
    alphas = [None]
    pi = None
    if spec.soft:
        pi = torch.softmax(th["alpha"], 1).detach().numpy()
        alphas = list(itertools.product(range(spec.M + 1), repeat=spec.k))
    total = 0.0
    for bits in itertools.product([0, 1], repeat=d):
        b = np.array(bits)
        pw = np.prod(np.where(b == 1, p, 1 - p))
        if pw == 0:
            continue
        w, off = {}, 0
        for k_, s in zip(keys, sizes):
            w[k_] = b[off:off + s].reshape(spec.shapes()[k_])
            off += s
        for a in alphas:
            pa = 1.0
            if a is not None:
                w["alpha"] = np.array(a)
                pa = np.prod([pi[t, a[t]] for t in range(spec.k)])
            total += pw * pa * discrete_loss(spec, w, X, y)
    return total
