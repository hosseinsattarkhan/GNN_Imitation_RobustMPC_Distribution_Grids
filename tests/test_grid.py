import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandapower as pp
from gdo.grid import build_ieee33
from gdo.system import EMSSystem


def test_radial_structure():
    g = build_ieee33(); D, R, X = g.matrices()
    assert g.n == 33 and (g.parent[1:] >= 0).all()
    assert (R >= 0).all() and np.allclose(R, R.T) and np.allclose(X, X.T)   # nonnegativity used by the robust margin proof


def test_lindistflow_vs_ac():
    """LinDistFlow voltage error vs Newton-Raphson AC power flow on the base case (u = |V|^2)."""
    s = EMSSystem(); g = s.g
    net = g.net; net.ext_grid.at[net.ext_grid.index[0], "vm_pu"] = np.sqrt(s.u0)
    for b, li in zip(net.load.bus, net.load.index):
        net.load.at[li, "p_mw"] = g.pd[b]; net.load.at[li, "q_mvar"] = g.qd[b]
    pp.runpp(net, numba=False)
    u_ac = net.res_bus.vm_pu.values[1:] ** 2
    u_lin = s.u0 - 2 * (s.R @ g.pd[1:] + s.X @ g.qd[1:])
    err = np.abs(u_ac - u_lin).max()
    assert err < 0.015 and (u_lin - u_ac).min() > -1e-4   # AC is below the lossless linear model
    print("max |u_ac-u_lin| =", err)


def test_robust_margin_is_exact_under_linear_model():
    """Worst-case corner of the uncertainty box reaches (but never exceeds) the analytic margin m_i."""
    s = EMSSystem(); rng = np.random.default_rng(0)
    g = s.g; pd = g.pd * 0.9; qd = g.qd * 0.9; pres = np.full(s.W_, 0.5)
    dP = s.eps_load * pd.copy(); dQ = s.eps_load * qd.copy()
    for k, b in enumerate(s.res_bus): dP[b] += s.eps_res * pres[k]
    m = 2 * (s.R @ dP[1:] + s.X @ dQ[1:])
    worst = 0
    for _ in range(200):
        e_r = rng.choice([-1, 1], s.W_) * s.eps_res; e_l = rng.choice([-1, 1]) * s.eps_load
        p = pd * (1 + e_l); q = qd * (1 + e_l)
        for k, b in enumerate(s.res_bus): p[b] -= pres[k] * (1 + e_r[k] / s.eps_res * s.eps_res)
        p0 = pd.copy(); q0 = qd.copy()
        for k, b in enumerate(s.res_bus): p0[b] -= pres[k]
        d = 2 * (s.R @ (p[1:] - p0[1:]) + s.X @ (q[1:] - q0[1:]))
        worst = max(worst, (np.abs(d) - m).max())
    assert worst <= 1e-12
