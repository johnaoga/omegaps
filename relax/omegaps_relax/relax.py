"""Competing relaxations of the same circuits (experiment E1).

Each method maps parameters theta in [0,1] (plus alpha logits) to a per-example relaxed
error, and comes with its own native discretisation (threshold at 1/2, argmax for alpha).

  exact    the exact expectation E[L(W)] of omegaps_relax.tasks (this project)
  naive    probabilities propagated gate by gate as if every gate's inputs were
           independent (DiffLogic-style). Exact for CL; inexact for RL, PDT, CC, whose
           top gates combine mutually exclusive events.
  godel    Goedel / min-max fuzzy semantics (LoH-style): AND = min, OR = max, NOT = 1 - x
  wthresh  weighted-threshold neurons with an annealed temperature (DR-Net / bundle
           Soft-NAND style): pattern = sigmoid(tau * (1/2 - sum_j a_j (1 - x_j)))
  ste      straight-through: the forward pass uses the rounded parameters, the backward
           pass the identity; its relaxed loss is the discrete loss by construction
"""
from __future__ import annotations

import torch

from . import tasks as T

METHODS = ("exact", "naive", "godel", "wthresh", "ste")
EXTRA_METHODS = ("hybrid",)  # wthresh then exact (train.fit)


def _top_naive(spec, th, P):
    t = spec.task
    if t == "cl":
        return T.top_expected(spec, th, P)
    if t == "rl":
        none_before = torch.cumprod(torch.cat([torch.ones_like(P[:, :1]), 1.0 - P], 1), 1)
        fire = torch.cat([P * none_before[:, :-1], none_before[:, -1:]], 1)
        return 1.0 - torch.prod(1.0 - fire * th["L"][None, :], 1)
    if t == "pdt":
        leaves = []
        for leaf in range(1 << spec.depth):
            pr = torch.ones_like(P[:, 0])
            for node, left in T.leaf_path(spec.depth, leaf):
                pr = pr * (P[:, node] if left else 1.0 - P[:, node])
            leaves.append(pr)
        Lf = torch.stack(leaves, 1)
        return 1.0 - torch.prod(1.0 - Lf * th["L"][None, :], 1)
    if t == "cc":
        Q = 1.0 - P
        k = P.shape[1]
        only = []
        for c in range(k):
            others = torch.cat([Q[:, :c], Q[:, c + 1:]], 1)
            only.append(P[:, c] * torch.prod(others, 1))
        return 1.0 - torch.prod(1.0 - torch.stack(only, 1), 1)
    raise ValueError(t)


def _godel(spec, th, X):
    A = th["A"]
    lit = 1.0 - (1.0 - X)[:, None, :] * A[None, :, :]
    P = lit.min(2).values  # AND = min
    t = spec.task
    if t == "cl":
        return torch.minimum(th["S"][None, :], P).max(1).values
    if t == "rl":
        outs, notbefore = [], torch.ones_like(P[:, 0])
        for r in range(P.shape[1]):
            fire = torch.minimum(P[:, r], notbefore)
            outs.append(torch.minimum(fire, th["L"][r].expand_as(fire)))
            notbefore = torch.minimum(notbefore, 1.0 - P[:, r])
        outs.append(torch.minimum(notbefore, th["L"][-1].expand_as(notbefore)))
        return torch.stack(outs, 1).max(1).values
    if t == "pdt":
        outs = []
        for leaf in range(1 << spec.depth):
            pr = torch.ones_like(P[:, 0])
            for node, left in T.leaf_path(spec.depth, leaf):
                pr = torch.minimum(pr, P[:, node] if left else 1.0 - P[:, node])
            outs.append(torch.minimum(pr, th["L"][leaf].expand_as(pr)))
        return torch.stack(outs, 1).max(1).values
    if t == "cc":
        k = P.shape[1]
        outs = []
        for c in range(k):
            v = P[:, c]
            for o in range(k):
                if o != c:
                    v = torch.minimum(v, 1.0 - P[:, o])
            outs.append(v)
        return torch.stack(outs, 1).max(1).values
    raise ValueError(t)


def relaxed_errors(method, spec, th, X, y, tau=1.0):
    """Per-example relaxed error of `method` (BMF is not part of E1)."""
    if method == "exact":
        return T.expected_errors(spec, th, X, y)
    target = torch.ones(X.shape[0], dtype=X.dtype) if spec.task == "cc" else y
    if method == "naive":
        out = _top_naive(spec, th, T.pattern_probs(spec, th, X))
    elif method == "godel":
        out = _godel(spec, th, X)
    elif method == "wthresh":
        A = th["A"]
        if spec.soft:  # alpha-gate: sigmoid(tau (sum_j a_j x_j - E[alpha] + 1/2)) (X2 starts)
            pi = torch.softmax(th["alpha"], 1)
            ea = pi @ torch.arange(pi.shape[1], dtype=pi.dtype)
            z = X @ A.T - ea[None, :] + 0.5
        else:
            z = 0.5 - (1.0 - X) @ A.T  # N x k
        P = torch.sigmoid(tau * z)
        out = T.top_expected(spec, th, P)
    elif method == "ste":
        hard = {}
        for k_, v in th.items():
            if k_ == "alpha":
                oh = torch.nn.functional.one_hot(v.argmax(1), v.shape[1]).to(v.dtype) * 120.0 - 60.0
                hard[k_] = oh + v - v.detach()
            else:
                hard[k_] = (v > 0.5).to(v.dtype) + v - v.detach()
        out = T.top_expected(spec, hard, T.pattern_probs(spec, hard, X))
    else:
        raise ValueError(method)
    return torch.where(target > 0.5, 1.0 - out, out)


def native_round(method, th):
    """Each method's own discretisation: threshold 1/2 (argmax for alpha)."""
    return T.to_discrete(th)
