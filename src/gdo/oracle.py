"""Perfect-foresight convex reference (replaces the paper's mislabeled 'perfect-hindsight MILP').
Solves the whole-day QP with realised RES/load, LinDistFlow grid constraints (no robust margin by default), exact
storage/ramp/DR coupling. No integer variables exist in the model (no unit commitment) -> it is a QP, not a MILP.
It is a lower bound for online policies on the same linear model; its AC feasibility is measured separately."""
from __future__ import annotations
import numpy as np, cvxpy as cp
from .system import EMSSystem


def solve_oracle(sys_: EMSSystem, pd_real, qd_real, pres_real, price, margin_system: EMSSystem = None, solver="CLARABEL"):
    """pd_real, qd_real: (T,n) p.u.; pres_real: (T,W); price: (T,). margin_system: system whose rhs() (with margins) to use."""
    ms = margin_system or sys_
    T, nx, S, a, sl = sys_.T, sys_.nx, sys_.S_, sys_.a, sys_.sl
    X = cp.Variable((T, nx)); E = cp.Variable((T + 1, S))
    emax = np.asarray(a.ess_emax); emin = a.emin_frac * emax; eta = a.ess_eta
    cons = [E[0] == 0.5 * emax, E[T] >= 0.5 * emax, E[1:] >= emin, E[1:] <= emax]
    cost = 0
    ng = sys_.n_soft + 0
    nrow_dev = sys_.G.shape[0] - 2 * S
    for t in range(T):
        h = ms.rhs(pd_real[t], qd_real[t], pres_real[t], 0.5 * emax, t)[:nrow_dev]
        cons += [sys_.G[:nrow_dev] @ X[t] <= h]
        cons += [E[t + 1] == E[t] + sys_.dt * (eta * X[t, sl["pch"]] - X[t, sl["pdis"]] / eta)]
        pg = X[t, sl["pg"]]
        cons += [pg >= 0, pg <= np.asarray(a.gen_pmax), X[t, sl["qg"]] <= 0.436 * np.asarray(a.gen_pmax), X[t, sl["qg"]] >= -0.436 * np.asarray(a.gen_pmax)]
        if t > 0: cons += [pg - X[t - 1, sl["pg"]] <= np.asarray(a.gen_ramp), X[t - 1, sl["pg"]] - pg <= np.asarray(a.gen_ramp)]
        cons += [X[t, sl["pch"]] >= 0, X[t, sl["pch"]] <= a.ess_pmax, X[t, sl["pdis"]] >= 0, X[t, sl["pdis"]] <= a.ess_pmax]
        base = a.dr_frac * np.array([sys_.g.pd[b] for b in a.dr_bus])
        cons += [cp.abs(X[t, sl["dr"]]) <= base]
        cons += [X[t, sl["curt"]] >= 0, X[t, sl["curt"]] <= pres_real[t], cp.abs(X[t, sl["qw"]]) <= 0.436 * pres_real[t]]
        psl = (sys_.Mp[1:].sum(0) @ X[t]) + float(sum(pd_real[t][1:]) - pres_real[t].sum())
        cost += sum(ab[0] * cp.square(pg[k]) + ab[1] * pg[k] for k, ab in enumerate(a.gen_cost)) * sys_.dt
        cost += cp.maximum((price[t] + sys_.grid_fee) * psl, price[t] * psl) * sys_.dt   # convex since import price >= export price
        cost += sys_.curt_cost * cp.sum(X[t, sl["curt"]]) * sys_.dt + sys_.ess_deg * cp.sum(X[t, sl["pch"]] + X[t, sl["pdis"]]) * sys_.dt
        cost += sys_.dr_cost * cp.sum(cp.abs(X[t, sl["dr"]])) * sys_.dt
    cons += [cp.sum(X[:, sl["dr"]], axis=0) == 0]
    prob = cp.Problem(cp.Minimize(cost), cons)
    prob.solve(solver=solver)
    return prob.value, (X.value if X.value is not None else None), prob.status
