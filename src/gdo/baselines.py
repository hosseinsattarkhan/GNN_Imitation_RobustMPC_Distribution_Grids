"""Non-learning baselines. Each returns act(env)->z in [-1,1]^nx, executed through the same env (so identical AC validation)."""
from __future__ import annotations
import numpy as np
import cvxpy as cp
from .projection import binding_rows
from .oracle import solve_oracle


def x_to_z(x, lo, hi):
    w = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    return np.clip(2 * (x - lo) / w - 1, -1, 1)


def rule_based(sys_, q_lo=0.3, q_hi=0.7):
    """Price-threshold heuristic: ESS charges in cheap hours, discharges in expensive ones; dispatchable gen runs when price exceeds
    its marginal cost at pmax; no reactive support, no DR, no curtailment."""
    sl, a = sys_.sl, sys_.a
    def act(env):
        h, lo, hi = env.current_bounds(); pr = env.price
        t = env.t; x = np.zeros(sys_.nx)
        if pr[t] <= np.quantile(pr, q_lo): x[sl["pch"]] = hi[sl["pch"]]
        elif pr[t] >= np.quantile(pr, q_hi): x[sl["pdis"]] = hi[sl["pdis"]]
        for k, ab in enumerate(a.gen_cost):
            pm = a.gen_pmax[k]; mc = 2 * ab[0] * pm + ab[1]
            x[sl["pg"].start + k] = hi[sl["pg"].start + k] if pr[t] > mc else lo[sl["pg"].start + k]
        return x_to_z(x, lo, hi)
    return act


def _mpc_qp(sys_, env, H, screen=True):
    T, nx, S, a, sl = sys_.T, sys_.nx, sys_.S_, sys_.a, sys_.sl
    t0 = env.t; H = min(H, T - t0); end = (t0 + H == T)
    emax = np.asarray(a.ess_emax); emin = a.emin_frac * emax; eta = a.ess_eta
    X = cp.Variable((H, nx)); E = cp.Variable((H + 1, S))
    nrow = sys_.G.shape[0] - 2 * S
    cons = [E[0] == env.E, E[1:] >= emin, E[1:] <= emax]
    if end: cons += [E[H] >= 0.5 * emax]
    lam = float(np.mean(env.price[t0:]) + 0.0)   # terminal energy valued at mean remaining price
    cost = 0
    base = a.dr_frac * np.array([sys_.g.pd[b] for b in a.dr_bus])
    for k in range(H):
        t = t0 + k
        pd, qd = env._pd_qd(t); pf = env.pres_f[t]
        hh = sys_.rhs(pd, qd, pf, 0.5 * emax, t)[:nrow]
        keep = np.arange(nrow)
        if screen:      # exact: rows that cannot bind anywhere in the (time-invariant-bound) device box
            lo, hi = sys_.box(pf, np.zeros(sys_.G_), np.zeros(sys_.K_), pd, 0)
            lo, hi = np.array(lo), np.array(hi)
            lo[sys_.sl["pg"]] = 0; hi[sys_.sl["pg"]] = a.gen_pmax
            lo[sys_.sl["dr"]] = -base; hi[sys_.sl["dr"]] = base
            for key in ("pch", "pdis"): lo[sys_.sl[key]] = 0; hi[sys_.sl[key]] = a.ess_pmax
            keep = binding_rows(sys_.G[:nrow], hh, lo, hi)
        cons += [E[k + 1] == E[k] + sys_.dt * (eta * X[k, sl["pch"]] - X[k, sl["pdis"]] / eta)]
        if len(keep): cons += [sys_.G[keep] @ X[k] <= hh[keep]]
        pg = X[k, sl["pg"]]; pgmax = np.asarray(a.gen_pmax); ramp = np.asarray(a.gen_ramp)
        prev = env.pg_prev if k == 0 else X[k - 1, sl["pg"]]
        cons += [pg >= 0, pg <= pgmax, pg - prev <= ramp, prev - pg <= ramp,
                 X[k, sl["qg"]] <= 0.436 * pgmax, X[k, sl["qg"]] >= -0.436 * pgmax,
                 X[k, sl["pch"]] >= 0, X[k, sl["pch"]] <= a.ess_pmax, X[k, sl["pdis"]] >= 0, X[k, sl["pdis"]] <= a.ess_pmax,
                 cp.abs(X[k, sl["dr"]]) <= base, X[k, sl["curt"]] >= 0, X[k, sl["curt"]] <= pf, cp.abs(X[k, sl["qw"]]) <= 0.436 * pf]
        psl = (sys_.Mp[1:].sum(0) @ X[k]) + float(sum(pd[1:]) - pf.sum())
        pr = env.price[t]
        cost += sum(ab[0] * cp.square(pg[j]) + ab[1] * pg[j] for j, ab in enumerate(a.gen_cost)) * sys_.dt
        cost += cp.maximum((pr + sys_.grid_fee) * psl, pr * psl) * sys_.dt
        cost += sys_.curt_cost * cp.sum(X[k, sl["curt"]]) * sys_.dt + sys_.ess_deg * cp.sum(X[k, sl["pch"]] + X[k, sl["pdis"]]) * sys_.dt
        cost += sys_.dr_cost * cp.sum(cp.abs(X[k, sl["dr"]])) * sys_.dt
    drs = env.dr_cum + cp.sum(X[:, sl["dr"]], axis=0)
    rem = T - (t0 + H)
    cons += [drs == 0] if end else [cp.abs(drs) <= rem * base]
    if not end: cost -= lam * cp.sum(E[H]) * 1.0
    prob = cp.Problem(cp.Minimize(cost), cons)
    prob.solve(solver="CLARABEL")
    return (X.value[0] if X.value is not None else None), prob


def mpc(sys_, H=8, screen=True):
    """Receding-horizon QP on forecasts with the same robust-tightened constraints (H=1 -> myopic one-step QP)."""
    stats = dict(solver_ms=[], fails=0)
    def act(env):
        x, prob = _mpc_qp(sys_, env, H, screen)
        stats["solver_ms"].append(1e3 * (prob.solver_stats.solve_time or 0.0))
        h, lo, hi = env.current_bounds()
        if x is None: stats["fails"] += 1; return np.zeros(sys_.nx)
        return x_to_z(x, lo, hi)
    act.stats = stats
    return act


def oracle_exec(sys_):
    """Perfect foresight (realised RES/load known for the whole day) with robust margins; the first-day plan is replayed."""
    cache = {}
    def act(env):
        if env.t == 0 or cache.get("date") != env.date:
            T = sys_.T
            pd = np.stack([env._pd_qd(t, real=True)[0] for t in range(T)]); qd = np.stack([env._pd_qd(t, real=True)[1] for t in range(T)])
            pres = env.pres_f * (1 + env.eps_r)
            _, Xp, st = solve_oracle(sys_, pd, qd, pres, env.price, margin_system=sys_)
            cache.update(date=env.date, X=Xp, ok=Xp is not None)
        h, lo, hi = env.current_bounds()
        return x_to_z(cache["X"][env.t], lo, hi) if cache["ok"] else np.zeros(sys_.nx)
    return act
