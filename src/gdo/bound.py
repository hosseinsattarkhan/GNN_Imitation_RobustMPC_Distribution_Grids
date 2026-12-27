"""Clairvoyant lower bound over the SAME feasible set as the projection filter.

Constraints: those the filter imposes on any online policy (forecast-based robust-tightened rows, storage
reachability window, ramps, DR reachability). Objective: cost under REALISED load/RES. Losses are neglected
in the optimisation; the plan is also replayed on AC power flow. Because every filtered, fallback-free
trajectory is feasible for this convex programme, its optimum lower-bounds their linear-model cost.
"""
from __future__ import annotations
import numpy as np, cvxpy as cp
from .projection import binding_rows


def solve_bound(env):
    """env must have just been reset (noise for the day already drawn)."""
    s = env.s; a = s.a; T, S, nx, sl, dt = s.T, s.S_, s.nx, s.sl, s.dt
    X = cp.Variable((T, nx)); E = 0.5 * np.asarray(a.ess_emax); pgmax = np.asarray(a.gen_pmax); ramp = np.asarray(a.gen_ramp)
    base = a.dr_frac * np.array([s.g.pd[b] for b in a.dr_bus]); ng = s.G.shape[0] - 2 * S
    cons, cost, Et, C, pg_prev = [], 0, E, 0, np.zeros(s.G_)
    for t in range(T):
        pdf, qdf = env._pd_qd(t); pf = env.pres_f[t]
        h = s.rhs(pdf, qdf, pf, np.zeros(S), t)
        e_hi, e_lo = h[ng:ng + S], -h[ng + S:]
        x = X[t]; pg = x[sl["pg"]]
        lo, hi = s.box(pf, np.zeros(s.G_), np.zeros(s.K_), pdf, 0)     # time-invariant device bounds
        lo_, hi_ = np.array(lo), np.array(hi)
        lo_[sl["pg"]] = 0; hi_[sl["pg"]] = pgmax; lo_[sl["dr"]] = -base; hi_[sl["dr"]] = base
        for k in ("pch", "pdis"): lo_[sl[k]] = 0; hi_[sl[k]] = a.ess_pmax
        keep = binding_rows(s.G[:ng], h[:ng], lo_, hi_)
        if len(keep): cons += [s.G[keep] @ x <= h[keep]]
        for k in ("qg", "pch", "pdis", "curt", "qw"): cons += [x[sl[k]] >= lo[sl[k]], x[sl[k]] <= hi[sl[k]]]
        cons += [pg >= 0, pg <= pgmax, pg - pg_prev <= ramp, pg_prev - pg <= ramp, cp.abs(x[sl["dr"]]) <= base]
        Et = Et + dt * (a.ess_eta * x[sl["pch"]] - x[sl["pdis"]] / a.ess_eta); cons += [Et >= e_lo, Et <= e_hi]
        C = C + x[sl["dr"]]; cons += [cp.abs(C) <= (T - t - 1) * base]
        pdr, _ = env._pd_qd(t, real=True); pres = pf * (1 + env.eps_r[t])
        # applied curtailment r = min(commanded, realised): relaxed to r <= both and r >= command - max(forecast - realised, 0); valid for every trajectory
        r = cp.Variable(s.sl["curt"].stop - s.sl["curt"].start, nonneg=True); cons += [r <= x[sl["curt"]], r <= pres, r >= x[sl["curt"]] - np.maximum(pf - pres, 0)]
        Mc = s.Mp[1:].sum(0)
        psl = Mc @ x - Mc[sl["curt"]] @ x[sl["curt"]] + Mc[sl["curt"]] @ r + float(pdr[1:].sum() - pres.sum())
        pr = env.price[t]
        cost += sum(ab[0] * cp.square(pg[j]) + ab[1] * pg[j] for j, ab in enumerate(a.gen_cost)) * dt
        cost += cp.maximum((pr + s.grid_fee) * psl, pr * psl) * dt
        cost += s.curt_cost * cp.sum(r) * dt + s.ess_deg * cp.sum(x[sl["pch"]] + x[sl["pdis"]]) * dt
        cost += s.dr_cost * cp.sum(cp.abs(x[sl["dr"]])) * dt
        pg_prev = pg
    prob = cp.Problem(cp.Minimize(cost), cons); prob.solve(solver="CLARABEL")
    return (float(prob.value), X.value) if X.value is not None else (None, None)
