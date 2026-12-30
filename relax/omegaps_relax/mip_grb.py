"""Gurobi MIP formulations of the omegaps circuits (same semantics as tasks.py / omegaps).

Used as a stronger exact reference than the HiGHS backend of omegaps (E2/E3 with Gurobi), and
for problems omegaps does not encode: exactly-one clustering with a minimum cluster size (E7)
and BMF on large matrices (E8).

Identical transactions are merged (with their positive / negative counts), so the model has
one circuit copy per distinct row. Every gate is linearised exactly (AND/OR of binaries with
the standard inequalities), so auxiliary variables can be continuous in [0, 1].

The returned dict ``w`` uses the tasks.py layout; callers should check
``tasks.discrete_loss(spec, w, X, y)`` against the reported objective.
"""
from __future__ import annotations

import math
import time

import numpy as np


def _gp():
    import gurobipy as gp  # noqa: WPS433 (optional dependency)
    return gp


def _merge_rows(X, y):
    """Distinct rows of X with their counts of positive and negative labels."""
    if y is None:
        y = np.ones(len(X), dtype=np.uint8)
    key = np.concatenate([X, y[:, None]], 1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    rows, idx = np.unique(uniq[:, :-1], axis=0, return_inverse=True)
    idx = idx.ravel()
    pos = np.zeros(len(rows))
    neg = np.zeros(len(rows))
    cnt = np.bincount(inv, minlength=len(uniq))
    for u in range(len(uniq)):
        r = idx[u]
        if uniq[u, -1] == 1:
            pos[r] += cnt[u]
        else:
            neg[r] += cnt[u]
    return rows, pos, neg


def _and(m, gp, out, ins, sense="both"):
    """out = AND(ins) for binary-valued expressions."""
    if sense in ("both", "up"):
        for v in ins:
            m.addConstr(out <= v)
    if sense in ("both", "down"):
        m.addConstr(out >= gp.quicksum(ins) - (len(ins) - 1))


def _or(m, gp, out, ins):
    for v in ins:
        m.addConstr(out >= v)
    m.addConstr(out <= gp.quicksum(ins))


def _leaf_path(depth, leaf):
    node, out = 0, []
    for level in range(depth):
        right = (leaf >> (depth - 1 - level)) & 1
        out.append((node, not right))
        node = 2 * node + 1 + right
    return out


def solve(spec, X, y, time_limit=3600.0, threads=1, warm=None, log_file=None, min_size=None,
          mip_focus=None, verbose=False, lam=0.0, hamming=None, lower_bound=None, cutoff=None, write=None):
    """Optimise the discrete loss of `spec` on (X, y) with Gurobi.

    min_size : CC only; every cluster must cover at least this many transactions.
    warm     : a discrete model (dict as in tasks.py) used as MIP start.
    hamming  : with `warm`, restrict to a Hamming ball of this radius around it (local branching).
    lower_bound : add the valid inequality  objective >= lower_bound  (a bound proved elsewhere).
    cutoff   : only solutions with objective <= cutoff are of interest (Gurobi Cutoff); with
               cutoff = best known - 1, "infeasible" proves the best known model optimal.
    write    : path prefix: write the model as <write>.mps (and the warm start as <write>.mst), do not solve.
    Returns dict(w, obj, bound, gap, status, runtime, n_vars, n_constrs, trajectory).
    """
    gp = _gp()
    GRB = gp.GRB
    task = spec.task
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 1 if (verbose or log_file) else 0)
    if log_file:
        env.setParam("LogFile", str(log_file))
        env.setParam("LogToConsole", 1 if verbose else 0)
    env.start()
    m = gp.Model(env=env)
    m.Params.TimeLimit = time_limit
    m.Params.Threads = threads
    if mip_focus is not None:
        m.Params.MIPFocus = mip_focus
    k, d = spec.k, spec.m

    if task == "bmf":
        return _solve_bmf(m, gp, GRB, spec, X, time_limit, warm, hamming)

    rows, pos, neg = _merge_rows(X, y if task != "cc" else None)
    R = len(rows)
    A = m.addVars(k, d, vtype=GRB.BINARY, name="A")
    alpha = None
    if spec.soft:
        alpha = m.addVars(k, vtype=GRB.INTEGER, lb=0, ub=spec.M, name="alpha")
    # cover variables c[t, r]
    c = m.addVars(k, R, lb=0.0, ub=1.0, name="c")
    for t in range(k):
        for r in range(R):
            x = rows[r]
            if not spec.soft:
                miss = np.flatnonzero(x == 0)
                if len(miss) == 0:
                    m.addConstr(c[t, r] == 1)
                    continue
                for j in miss:
                    m.addConstr(c[t, r] <= 1 - A[t, j])
                m.addConstr(c[t, r] >= 1 - gp.quicksum(A[t, j] for j in miss))
            else:
                c[t, r].VType = GRB.BINARY
                pres = np.flatnonzero(x == 1)
                cnt = gp.quicksum(A[t, j] for j in pres)
                big = spec.M + 1
                # c = 1  <=>  cnt >= alpha
                m.addConstr(cnt - alpha[t] >= -big * (1 - c[t, r]))
                m.addConstr(cnt - alpha[t] <= -1 + (len(pres) + 1) * c[t, r])

    out = m.addVars(R, lb=0.0, ub=1.0, name="out")
    extra_obj = 0
    if task == "cl":
        S = m.addVars(k, vtype=GRB.BINARY, name="S")
        z = m.addVars(k, R, lb=0.0, ub=1.0, name="z")
        for r in range(R):
            for t in range(k):
                _and(m, gp, z[t, r], [S[t], c[t, r]])
            _or(m, gp, out[r], [z[t, r] for t in range(k)])
        top = dict(S=S)
    elif task == "rl":
        L = m.addVars(k + 1, vtype=GRB.BINARY, name="L")
        nb = m.addVars(k + 1, R, lb=0.0, ub=1.0, name="nb")  # no rule before r covers
        f = m.addVars(k + 1, R, lb=0.0, ub=1.0, name="f")    # rule r decides (k = default)
        g = m.addVars(k + 1, R, lb=0.0, ub=1.0, name="g")    # rule r decides and predicts 1
        for r in range(R):
            m.addConstr(nb[0, r] == 1)
            for t in range(k):
                _and(m, gp, nb[t + 1, r], [nb[t, r], 1 - c[t, r]])
                _and(m, gp, f[t, r], [nb[t, r], c[t, r]])
            m.addConstr(f[k, r] == nb[k, r])
            for t in range(k + 1):
                _and(m, gp, g[t, r], [f[t, r], L[t]])
            m.addConstr(out[r] == gp.quicksum(g[t, r] for t in range(k + 1)))
        top = dict(L=L)
    elif task == "pdt":
        nl = 1 << spec.depth
        L = m.addVars(nl, vtype=GRB.BINARY, name="L")
        reach = m.addVars(nl, R, lb=0.0, ub=1.0, name="reach")
        g = m.addVars(nl, R, lb=0.0, ub=1.0, name="g")
        for r in range(R):
            for leaf in range(nl):
                lits = [c[node, r] if left else 1 - c[node, r] for node, left in _leaf_path(spec.depth, leaf)]
                _and(m, gp, reach[leaf, r], lits)
                _and(m, gp, g[leaf, r], [reach[leaf, r], L[leaf]])
            m.addConstr(out[r] == gp.quicksum(g[leaf, r] for leaf in range(nl)))
        top = dict(L=L)
    elif task == "cc":
        # out = exactly one cluster covers; target 1 for every row: error = 1 - out
        e1 = m.addVars(k, R, lb=0.0, ub=1.0, name="only")
        for r in range(R):
            for t in range(k):
                # only_t = c_t AND NOT c_o for all o != t
                _and(m, gp, e1[t, r], [c[t, r]] + [1 - c[o, r] for o in range(k) if o != t])
            m.addConstr(out[r] == gp.quicksum(e1[t, r] for t in range(k)))
        if min_size:
            w_rows = pos + neg
            for t in range(k):
                m.addConstr(gp.quicksum(w_rows[r] * c[t, r] for r in range(R)) >= min_size)
        top = {}
    else:
        raise ValueError(task)

    if task == "cc":
        err = gp.quicksum((pos[r] + neg[r]) * (1 - out[r]) for r in range(R))
    else:
        err = gp.quicksum(pos[r] * (1 - out[r]) + neg[r] * out[r] for r in range(R))
    if lam:
        extra_obj = lam * gp.quicksum(A[t, j] for t in range(k) for j in range(d))
    m.setObjective(err + extra_obj, GRB.MINIMIZE)
    if lower_bound is not None:
        m.addConstr(err + extra_obj >= lower_bound, name="imposed_lower_bound")
    if cutoff is not None:
        m.Params.Cutoff = cutoff

    binvars = {"A": A, **top}
    if warm is not None:
        for key, vv in binvars.items():
            arr = np.asarray(warm[key])
            for idx, var in vv.items():
                var.Start = float(arr[idx] if isinstance(idx, tuple) else arr[idx])
        if spec.soft:
            for t in range(k):
                alpha[t].Start = float(warm["alpha"][t])
        if hamming is not None:
            terms = []
            for key, vv in binvars.items():
                arr = np.asarray(warm[key])
                for idx, var in vv.items():
                    v0 = arr[idx] if isinstance(idx, tuple) else arr[idx]
                    terms.append(1 - var if v0 else var)
            m.addConstr(gp.quicksum(terms) <= hamming, name="local_branching")
    if write:
        m.update()
        m.write(write + ".mps")
        info = dict(written=write, n_vars=m.NumVars, n_constrs=m.NumConstrs, n_rows_merged=R, w=None, obj=None)
        if warm is not None:
            m.write(write + ".mst")
            # the .mst sets only the model's own variables; Gurobi completes it (auxiliary variables) as the
            # first incumbent: stop there and write the full assignment, for solvers that need one (F11)
            m.Params.SolutionLimit = 1
            m.Params.Heuristics = 0
            m.Params.Presolve = 0
            m.optimize()
            if m.SolCount:
                m.write(write + ".sol")
                info["start_obj"] = float(m.ObjVal)
        return info
    return _optimize(m, GRB, spec, binvars, alpha, R)


def _optimize(m, GRB, spec, binvars, alpha, R, extra_info=None):
    traj = []

    def cb(model, where):
        if where == GRB.Callback.MIP:
            traj.append((model.cbGet(GRB.Callback.RUNTIME), model.cbGet(GRB.Callback.MIP_OBJBST),
                         model.cbGet(GRB.Callback.MIP_OBJBND)))

    t0 = time.time()
    m.optimize(cb)
    res = dict(status=int(m.Status), runtime=time.time() - t0, n_vars=m.NumVars,
               n_constrs=m.NumConstrs, n_rows_merged=R, sol_count=int(m.SolCount))
    res["bound"] = float(m.ObjBound) if m.SolCount or m.Status == GRB.OPTIMAL else None
    # thin the trajectory: keep points where incumbent or bound changed
    thin, last = [], None
    for p in traj:
        if last is None or p[1] != last[1] or abs(p[2] - last[2]) > 1e-6:
            thin.append(p)
            last = p
    res["trajectory"] = thin
    if m.SolCount == 0:
        res.update(w=None, obj=None, gap=None)
        return res
    w = {}
    for key, vv in binvars.items():
        shape = spec.shapes()[key]
        arr = np.zeros(shape, dtype=np.int64)
        for idx, var in vv.items():
            arr[idx] = int(round(var.X))
        w[key] = arr
    if alpha is not None:
        w["alpha"] = np.array([int(round(alpha[t].X)) for t in range(spec.k)], dtype=np.int64)
    res.update(w=w, obj=float(m.ObjVal), gap=float(m.MIPGap),
               proved_optimal=bool(m.Status == GRB.OPTIMAL))
    if extra_info:
        res.update(extra_info)
    return res


def _solve_bmf(m, gp, GRB, spec, X, time_limit, warm, hamming):
    """BMF: cell (t, i) = OR_r (R_rt AND C_ri). Variables per cell: one product per factor."""
    n, d, k = X.shape[0], X.shape[1], spec.k
    Rv = m.addVars(k, n, vtype=GRB.BINARY, name="R")
    Cv = m.addVars(k, d, vtype=GRB.BINARY, name="C")
    errs = []
    for t in range(n):
        for i in range(d):
            p = [m.addVar(lb=0.0, ub=1.0) for _ in range(k)]
            cell = m.addVar(lb=0.0, ub=1.0)
            if X[t, i]:
                # want cell = 1: only the upper bounds matter (cell <= sum p, p <= R, p <= C)
                for r in range(k):
                    m.addConstr(p[r] <= Rv[r, t])
                    m.addConstr(p[r] <= Cv[r, i])
                m.addConstr(cell <= gp.quicksum(p))
                errs.append(1 - cell)
            else:
                # want cell = 0: only the lower bounds matter (cell >= p >= R + C - 1)
                for r in range(k):
                    m.addConstr(p[r] >= Rv[r, t] + Cv[r, i] - 1)
                    m.addConstr(cell >= p[r])
                errs.append(cell)
    m.setObjective(gp.quicksum(errs), GRB.MINIMIZE)
    binvars = {"R": Rv, "C": Cv}
    if warm is not None:
        for key, vv in binvars.items():
            arr = np.asarray(warm[key])
            for idx, var in vv.items():
                var.Start = float(arr[idx])
    return _optimize(m, GRB, spec, binvars, None, n * d)


def solution_with_check(spec, X, y, res, discrete_loss, **kw):
    """Attach the Python-evaluated loss of the MIP solution (must equal the MIP objective)."""
    if res.get("w") is None:
        res["check_loss"] = None
        return res
    res["check_loss"] = float(discrete_loss(spec, res["w"], X, y, **kw))
    res["check_ok"] = bool(abs(res["check_loss"] - res["obj"]) < 1e-6 * max(1.0, abs(res["obj"])) + 1e-6)
    return res


def ceil_frac(frac, n):
    return int(math.ceil(frac * n))
