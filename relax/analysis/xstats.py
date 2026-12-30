"""Shared tests for the X summaries: dataset-level Wilcoxon (Holm), Friedman + Nemenyi CD, and the
Bayesian signed-rank test with a region of practical equivalence (Benavoli et al., JMLR 2017)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def table(df, fmt=".3f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:{fmt}}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    try:
        return float(stats.wilcoxon(a, b, zero_method="pratt").pvalue)
    except ValueError:
        return 1.0


def bayes_signed_rank(d, rope=0.01, s=0.5, samples=20000, seed=0):
    """Posterior probabilities (left, rope, right) that the difference d (a - b, per dataset) lies
    below -rope, inside [-rope, rope], above rope. Dirichlet process prior with a pseudo-observation
    at 0 of weight s (Benavoli et al. 2017)."""
    d = np.asarray(d, float)
    z = np.concatenate([[0.0], d])
    n = len(z)
    S = z[:, None] + z[None, :]
    L, R_ = (S < -2 * rope).astype(float), (S > 2 * rope).astype(float)
    Rp = 1 - L - R_
    rng = np.random.default_rng(seed)
    alpha = np.concatenate([[s], np.ones(n - 1)])
    W = rng.dirichlet(alpha, samples)
    pl = np.einsum("si,ij,sj->s", W, L, W)
    pr = np.einsum("si,ij,sj->s", W, R_, W)
    pp = np.einsum("si,ij,sj->s", W, Rp, W)
    win = np.argmax(np.stack([pl, pp, pr], 1), 1)
    return tuple(float((win == k).mean()) for k in range(3))


def friedman_nemenyi(A):
    """A: datasets x methods (higher is better). Returns (chi2, p, CD, ranks DataFrame)."""
    K, N = A.shape[1], A.shape[0]
    chi, pf = stats.friedmanchisquare(*[A[c].values for c in A.columns])
    q = stats.studentized_range.ppf(0.95, K, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(K * (K + 1) / (6 * N))
    ranks = A.rank(axis=1, ascending=False).mean().sort_values()
    rk = pd.DataFrame(dict(method=ranks.index, avg_rank=ranks.values, mean=A[ranks.index].mean().values))
    rk["within_CD_of_best"] = rk.avg_rank - ranks.iloc[0] <= cd
    return chi, pf, cd, rk


def versus(A, ours, baselines, rope=0.01):
    """Wilcoxon (Holm over baselines) + Bayesian signed-rank, `ours` against each baseline."""
    rows = []
    for b in baselines:
        s = A[[ours, b]].dropna()
        d = s[ours] - s[b]
        l, r, rr = bayes_signed_rank(d.values, rope)
        rows.append(dict(ours=ours, baseline=b, n=len(s), mean_diff=100 * d.mean(), wins=int((d > 1e-9).sum()),
                         ties=int((d.abs() <= 1e-9).sum()), losses=int((d < -1e-9).sum()), p=wilcoxon(s[ours], s[b]),
                         P_worse=l, P_rope=r, P_better=rr))
    W = pd.DataFrame(rows)
    if len(W):
        W["p_holm"] = holm(W["p"].values)
    return W
