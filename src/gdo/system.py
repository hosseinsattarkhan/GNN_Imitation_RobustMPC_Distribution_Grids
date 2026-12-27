"""Energy-management system model: assets, linear constraint set G x <= h_t, box bounds, cost, projection data.

Decision vector x (per time step, p.u. on S_base=1 MVA):
  [ pg(G) , qg(G) , pch(S) , pdis(S) , dr(K) , curt(W) , qw(W) ]
All constraints in the projection are LINEAR (LinDistFlow + octagonal thermal polygon), so the projection is a QP.
Robustness: voltage/thermal/substation rows are tightened by a worst-case bound of the forecast-error box
(exact for LinDistFlow) plus an empirical AC-gap margin gamma (calibrated in scripts/calibrate_margin.py).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .grid import RadialGrid, build_ieee33


@dataclass
class Assets:
    gen_bus: list; gen_pmax: list; gen_ramp: list; gen_cost: list      # cost: (a,b) in EUR/MWh^2 , EUR/MWh
    ess_bus: list; ess_pmax: list; ess_emax: list; ess_eta: float = 0.95
    pv_bus: list = field(default_factory=list); pv_rated: list = field(default_factory=list)
    wind_bus: list = field(default_factory=list); wind_rated: list = field(default_factory=list)
    dr_bus: list = field(default_factory=list); dr_frac: float = 0.10
    grid_pmax: float = 4.0                      # substation limit [MW]
    emin_frac: float = 0.10


def default_assets_ieee33() -> Assets:
    return Assets(
        gen_bus=[3, 25], gen_pmax=[0.6, 0.6], gen_ramp=[0.3, 0.3], gen_cost=[(40.0, 90.0), (50.0, 100.0)],
        ess_bus=[10, 21, 28], ess_pmax=[0.4, 0.4, 0.4], ess_emax=[1.6, 1.6, 1.6],
        pv_bus=[7, 14, 24, 30], pv_rated=[1.5, 1.5, 1.5, 1.5],
        wind_bus=[17], wind_rated=[1.5],
        dr_bus=[5, 12, 19, 26, 31], dr_frac=0.10, grid_pmax=4.0)


class EMSSystem:
    def __init__(self, grid: RadialGrid = None, assets: Assets = None, T=24, dt=1.0,
                 vmin=0.95, vmax=1.05, v0=1.02, eps_res=0.15, eps_load=0.05, gamma_lo=0.0057, gamma_hi=0.0, kappa_S=0.0,
                 curt_cost=150.0, ess_deg=5.0, dr_cost=20.0, grid_fee=100.0, export_factor=1.0, nseg=8):
        self.g = grid or build_ieee33(); self.a = assets or default_assets_ieee33()
        self.T, self.dt = T, dt
        self.umin, self.umax, self.u0 = vmin ** 2, vmax ** 2, v0 ** 2
        self.eps_res, self.eps_load = eps_res, eps_load
        self.kappa_S = kappa_S
        self.gamma_lo, self.gamma_hi = gamma_lo, gamma_hi   # AC-gap margins in u=|V|^2 (E-004; AC <= LinDistFlow, i.e. losses)
        self.curt_cost, self.ess_deg, self.dr_cost, self.grid_fee = curt_cost, ess_deg, dr_cost, grid_fee
        self.nseg = nseg
        a, n = self.a, self.g.n
        self.G_, self.S_, self.K_ = len(a.gen_bus), len(a.ess_bus), len(a.dr_bus)
        self.W_ = len(a.pv_bus) + len(a.wind_bus)
        self.res_bus = list(a.pv_bus) + list(a.wind_bus); self.res_rated = list(a.pv_rated) + list(a.wind_rated)
        G_, S_, K_, W_ = self.G_, self.S_, self.K_, self.W_
        self.sl = dict(pg=slice(0, G_), qg=slice(G_, 2 * G_), pch=slice(2 * G_, 2 * G_ + S_),
                       pdis=slice(2 * G_ + S_, 2 * G_ + 2 * S_), dr=slice(2 * G_ + 2 * S_, 2 * G_ + 2 * S_ + K_),
                       curt=slice(2 * G_ + 2 * S_ + K_, 2 * G_ + 2 * S_ + K_ + W_),
                       qw=slice(2 * G_ + 2 * S_ + K_ + W_, 2 * G_ + 2 * S_ + K_ + 2 * W_))
        self.nx = 2 * G_ + 2 * S_ + K_ + 2 * W_
        self.D, self.R, self.X = self.g.matrices()
        self._build_matrices()

    # ---------------- structure -----------------
    def _build_matrices(self):
        n, nx = self.g.n, self.nx
        Mp = np.zeros((n, nx)); Mq = np.zeros((n, nx)); sl, a = self.sl, self.a
        for k, b in enumerate(a.gen_bus):
            Mp[b, sl["pg"].start + k] = -1; Mq[b, sl["qg"].start + k] = -1
        for k, b in enumerate(a.ess_bus):
            Mp[b, sl["pch"].start + k] = 1; Mp[b, sl["pdis"].start + k] = -1
        for k, b in enumerate(a.dr_bus):
            Mp[b, sl["dr"].start + k] = 1
        for k, b in enumerate(self.res_bus):
            Mp[b, sl["curt"].start + k] = 1; Mq[b, sl["qw"].start + k] = -1
        self.Mp, self.Mq = Mp, Mq
        Mp_, Mq_ = Mp[1:], Mq[1:]
        self.Gv = 2 * (self.R @ Mp_ + self.X @ Mq_)                     # u = u_nom0 - Gv x
        ang = 2 * np.pi * np.arange(self.nseg) / self.nseg
        self.cs, self.sn = np.cos(ang), np.sin(ang)
        self.cosfac = np.cos(np.pi / self.nseg)
        rows = []
        for c, s in zip(self.cs, self.sn):
            rows.append(c * (self.D @ Mp_) + s * (self.D @ Mq_))        # (n-1, nx) per direction
        self.Gth = np.concatenate(rows, axis=0)                          # (nseg*(n-1), nx)
        self.Gsub = Mp_.sum(0, keepdims=True)                            # (1,nx)  slack import = sum pnet
        # ESS energy rows
        Ge = np.zeros((self.S_, self.nx)); eta = a.ess_eta
        for k in range(self.S_):
            Ge[k, sl["pch"].start + k] = eta * self.dt; Ge[k, sl["pdis"].start + k] = -self.dt / eta
        self.Ge = Ge
        # stacked G:  [volt-low ; volt-up ; thermal ; sub-up ; sub-low ; ess-up ; ess-low]
        self.G = np.vstack([self.Gv, -self.Gv, self.Gth, self.Gsub, -self.Gsub, Ge, -Ge])
        nv, nth = self.g.n - 1, self.Gth.shape[0]
        self.nrow = dict(vl=nv, vu=nv, th=nth, su=1, sl=1, eu=self.S_, el=self.S_)
        self.n_soft = 2 * nv + nth + 2                                   # rows that may be elastic (grid rows)

    # ---------------- per-step quantities -----------------
    def nominal_injection(self, pd_t, qd_t, pres_f):
        """Net consumption without controllable assets (forecast). pd_t,qd_t: (n,), pres_f: (W,) MW."""
        p0 = pd_t.copy(); q0 = qd_t.copy()
        for k, b in enumerate(self.res_bus): p0[b] -= pres_f[k]
        return p0, q0

    def rhs(self, pd_t, qd_t, pres_f, E, t):
        """h_t for G x <= h_t."""
        n = self.g.n; D, R, X = self.D, self.R, self.X
        p0, q0 = self.nominal_injection(pd_t, qd_t, pres_f)
        dP = self.eps_load * pd_t.copy(); dQ = self.eps_load * qd_t.copy()
        for k, b in enumerate(self.res_bus): dP[b] += self.eps_res * pres_f[k]
        u_nom = self.u0 - 2 * (R @ p0[1:] + X @ q0[1:])
        m_v = 2 * (R @ dP[1:] + X @ dQ[1:])
        h_vl = u_nom - (self.umin + m_v + self.gamma_lo)
        h_vu = (self.umax - m_v - self.gamma_hi) - u_nom
        absD = np.abs(D)
        mP, mQ = absD @ dP[1:], absD @ dQ[1:]
        P0e, Q0e = D @ p0[1:], D @ q0[1:]
        smax = self.g.smax[1:]
        h_th = np.concatenate([smax * (self.cosfac - self.kappa_S) - (abs(c) * mP + abs(s) * mQ) - (c * P0e + s * Q0e)
                               for c, s in zip(self.cs, self.sn)])
        dsub = dP[1:].sum(); psub0 = p0[1:].sum(); pm = self.a.grid_pmax
        h_su = np.array([pm - dsub - psub0]); h_sl = np.array([pm - dsub + psub0])
        eta, a = self.a.ess_eta, self.a
        emax = np.asarray(a.ess_emax); emin = self.a.emin_frac * emax
        # terminal recoverability: E_T >= E_target (= 50% of capacity)
        etarget = 0.5 * emax
        rem = self.T - t - 1
        e_lo = np.maximum(emin, etarget - rem * eta * np.asarray(a.ess_pmax) * self.dt)
        e_hi = np.minimum(emax, etarget + rem * np.asarray(a.ess_pmax) * self.dt / eta) if rem >= 0 else emax
        h_eu = e_hi - E; h_el = E - e_lo
        return np.concatenate([h_vl, h_vu, h_th, h_su, h_sl, h_eu, h_el])

    def box(self, pres_f, pg_prev, dr_cum, pd_t, t):
        a, sl = self.a, self.sl
        lo = np.zeros(self.nx); hi = np.zeros(self.nx)
        pgmax = np.asarray(a.gen_pmax); ramp = np.asarray(a.gen_ramp)
        lo[sl["pg"]] = np.maximum(0, pg_prev - ramp); hi[sl["pg"]] = np.minimum(pgmax, pg_prev + ramp)
        lo[sl["qg"]] = -0.436 * pgmax; hi[sl["qg"]] = 0.436 * pgmax
        lo[sl["pch"]] = 0; hi[sl["pch"]] = a.ess_pmax; lo[sl["pdis"]] = 0; hi[sl["pdis"]] = a.ess_pmax
        base = a.dr_frac * np.array([self.g.pd[b] for b in a.dr_bus])     # constant per-step shift capacity (peak-based)
        rem = self.T - t - 1
        # |C_t + dr_t| <= rem * base  guarantees the daily balance sum(dr)=0 stays reachable
        lo_dr = np.maximum(-base, -dr_cum - rem * base)
        hi_dr = np.minimum(base, -dr_cum + rem * base)
        if rem == 0: lo_dr = hi_dr = -dr_cum
        lo[sl["dr"]] = lo_dr; hi[sl["dr"]] = hi_dr
        lo[sl["curt"]] = 0; hi[sl["curt"]] = pres_f
        lo[sl["qw"]] = -0.436 * pres_f; hi[sl["qw"]] = 0.436 * pres_f
        hi = np.maximum(hi, lo)
        return lo, hi

    def cost(self, x, price_t, pnet_slack):
        """Operating cost [EUR] of one step. pnet_slack: slack import [MW] (>0 import)."""
        a, sl, dt = self.a, self.sl, self.dt
        pg = x[sl["pg"]]
        c = sum(ab[0] * p * p + ab[1] * p for ab, p in zip(a.gen_cost, pg)) * dt
        imp = max(pnet_slack, 0) * (price_t + self.grid_fee) - max(-pnet_slack, 0) * price_t
        c += imp * dt
        c += self.curt_cost * x[sl["curt"]].sum() * dt + self.ess_deg * (x[sl["pch"]] + x[sl["pdis"]]).sum() * dt
        c += self.dr_cost * np.abs(x[sl["dr"]]).sum() * dt
        return float(c)


def auto_assets(grid: RadialGrid, seed: int = 0) -> Assets:
    """Rule-based DER placement for any feeder (documented in docs/03): PV = 1.6x peak load (n/8 sites, >=4),
    wind = 0.4x peak load (1 site), ESS = 0.108x peak load power / 4 h energy (n/11 sites, >=3), 2-3 gensets
    (0.16x peak load each), DR on n/6 buses, substation limit = 1.1x peak load. Buses spread evenly (not leaves)."""
    n = grid.n; peak = float(grid.pd.sum())
    rng = np.random.default_rng(seed)
    load_buses = [i for i in range(1, n) if grid.pd[i] > 0]
    def pick(k, offset):
        idx = np.linspace(0, len(load_buses) - 1, k + 2)[1:-1]
        return [load_buses[int(min(len(load_buses) - 1, round(i + offset)))] for i in idx]
    npv = max(4, n // 8); nes = max(3, n // 11); ng = 2 if n < 60 else 3; nd = max(5, n // 6)
    pvb = pick(npv, 0); wb = pick(1, 2); esb = pick(nes, -1); gb = pick(ng, 1); drb = pick(nd, 0)
    return Assets(
        gen_bus=gb, gen_pmax=[0.16 * peak] * ng, gen_ramp=[0.08 * peak] * ng,
        gen_cost=[(40.0 + 10 * k, 90.0 + 10 * k) for k in range(ng)],
        ess_bus=esb, ess_pmax=[0.108 * peak * 3 / nes] * nes, ess_emax=[0.43 * peak * 3 / nes] * nes,
        pv_bus=pvb, pv_rated=[1.6 * peak / npv] * npv, wind_bus=wb, wind_rated=[0.4 * peak],
        dr_bus=drb, dr_frac=0.10, grid_pmax=1.1 * peak)


GRID_CFG = {  # name -> (builder kwargs, EMSSystem kwargs)
    "ieee33": dict(load_scale=1.0, v0=1.02),
    "ieee69": dict(load_scale=1.0, v0=1.02),
    "khodr141": dict(load_scale=1.5, v0=1.03, smax_floor_mva=1.2),   # floor chosen on TRAINING days (scripts/rate_141.py, E-037); was 0.8
}


def make_system(name: str = "ieee33", **kw) -> EMSSystem:
    from .grid import build_from_mpc
    cfg = dict(GRID_CFG[name]); ls = cfg.pop("load_scale")
    sf = cfg.pop("smax_factor", 1.5); fl = cfg.pop("smax_floor_mva", 0.8)   # rating = max(floor, factor x downstream base load)
    import json, pathlib
    gp = pathlib.Path(__file__).resolve().parents[2] / "configs" / "gamma.json"
    if gp.exists() and name in json.loads(gp.read_text()):
        gm = json.loads(gp.read_text())[name]; cfg.setdefault("gamma_lo", gm["gamma_lo"]); cfg.setdefault("gamma_hi", gm["gamma_hi"]); cfg.setdefault("kappa_S", gm.get("kappa_S", 0.0))
    cfg.update(kw)
    if name == "ieee33":
        return EMSSystem(build_ieee33(load_scale=ls), default_assets_ieee33(), **cfg)
    g = build_from_mpc({"ieee69": "case69", "khodr141": "case141"}[name], load_scale=ls, smax_factor=sf, smax_floor_mva=fl)
    return EMSSystem(g, auto_assets(g), **cfg)
