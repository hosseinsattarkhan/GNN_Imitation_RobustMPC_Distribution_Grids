"""Radial distribution grid + LinDistFlow (linearised DistFlow) matrices.

Per-unit system, S_base in MVA. Bus 0 is the substation (slack). Line e is indexed by its child bus e (1..n-1).
LinDistFlow (Baran & Wu 1989):   u_i = u_parent - 2 (r_i P_i + x_i Q_i),  u = |V|^2,
  P_i = sum of net consumption in the subtree of i  ->  u = u0 - 2 (R p + X q),  R = D' diag(r) D,  X = D' diag(x) D
where D[e, j] = 1 iff bus j lies in the subtree rooted at bus e.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandapower as pp
import pandapower.networks as pn


@dataclass
class RadialGrid:
    name: str
    sbase_mva: float
    vbase_kv: float
    parent: np.ndarray          # (n,) parent bus, parent[0] = -1
    r: np.ndarray               # (n,) p.u., r[0]=0 (line into bus i)
    x: np.ndarray
    smax: np.ndarray            # (n,) line apparent power limit [p.u.], smax[0] = inf
    pd: np.ndarray              # (n,) base active load [p.u.]
    qd: np.ndarray
    net: pp.pandapowerNet       # AC model (ground truth for validation)
    line_of_bus: np.ndarray     # (n,) pandapower line index feeding bus i (-1 for slack)

    @property
    def n(self): return len(self.parent)

    def matrices(self):
        n = self.n
        D = np.zeros((n - 1, n - 1))           # rows: lines (child bus 1..n-1), cols: buses 1..n-1
        for j in range(1, n):
            k = j
            while k != 0:
                D[k - 1, j - 1] = 1.0
                k = self.parent[k]
        R = D.T @ np.diag(self.r[1:]) @ D
        X = D.T @ np.diag(self.x[1:]) @ D
        return D, R, X


def build_ieee33(load_scale: float = 1.0, smax_floor_mva: float = 0.8, smax_factor: float = 1.5) -> RadialGrid:
    """Baran-Wu 33-bus feeder (pandapower case33bw). Load scaled; line limits derived from subtree load (assumption A-3)."""
    net = pn.case33bw()
    net.load["p_mw"] *= load_scale
    net.load["q_mvar"] *= load_scale
    net.line.drop(net.line.index[~net.line.in_service], inplace=True)   # drop 5 tie lines -> radial
    sb = 1.0                                                          # MVA
    vb = float(net.bus.vn_kv.iloc[0])
    zb = vb ** 2 / sb
    n = len(net.bus)
    parent = -np.ones(n, dtype=int); r = np.zeros(n); x = np.zeros(n); lob = -np.ones(n, dtype=int)
    # orient lines away from the ext_grid bus by BFS
    adj = {i: [] for i in range(n)}
    for li, row in net.line.iterrows():
        adj[row.from_bus].append((row.to_bus, li)); adj[row.to_bus].append((row.from_bus, li))
    root = int(net.ext_grid.bus.iloc[0]); seen = {root}; queue = [root]
    while queue:
        u = queue.pop(0)
        for v, li in adj[u]:
            if v in seen: continue
            seen.add(v); parent[v] = u; lob[v] = li
            l = net.line.loc[li]
            r[v] = l.r_ohm_per_km * l.length_km / zb; x[v] = l.x_ohm_per_km * l.length_km / zb
            queue.append(v)
    assert root == 0 and len(seen) == n
    pd = np.zeros(n); qd = np.zeros(n)
    for _, l in net.load.iterrows():
        pd[l.bus] += l.p_mw / sb; qd[l.bus] += l.q_mvar / sb
    # subtree peak load -> thermal limits
    sub = np.zeros(n)
    for j in range(1, n):
        k = j
        while k != 0:
            sub[k] += np.hypot(pd[j], qd[j]); k = parent[k]
    smax = np.full(n, np.inf)
    smax[1:] = np.maximum(smax_floor_mva / sb, smax_factor * sub[1:])
    return RadialGrid("ieee33", sb, vb, parent, r, x, smax, pd, qd, net, lob)


# ---------------------------------------------------------------------------------------------------------
# Additional feeders from MATPOWER data files (Baran & Wu 69-bus; Khodr 141-bus), stored in data/grids/
# ---------------------------------------------------------------------------------------------------------
from pathlib import Path as _P
_GRIDS = _P(__file__).resolve().parents[2] / "data" / "grids"


def _read_block(text, name):
    i = text.index(f"mpc.{name} = ["); j = text.index("];", i)
    rows = []
    for l in text[i:j].split("\n")[1:]:
        l = l.split("%")[0].replace(";", "").strip()
        if l: rows.append([float(v) for v in l.split()])
    return np.array(rows)


def build_from_mpc(case: str, load_scale=1.0, smax_floor_mva=0.8, smax_factor=1.5) -> RadialGrid:
    text = (_GRIDS / f"{case}.m").read_text()
    bus, br = _read_block(text, "bus"), _read_block(text, "branch")
    vb = float(bus[0, 9]); sb = 1.0; zb = vb ** 2 / sb
    n = len(bus)
    pd_mw, qd_mvar = bus[:, 2].copy(), bus[:, 3].copy()
    if case == "case141":      # kVA at 0.85 pf (see MATPOWER header)
        pd_mw, qd_mvar = pd_mw * 0.85 / 1e3, pd_mw * np.sin(np.arccos(0.85)) / 1e3
    else:                      # kW / kVAr
        pd_mw, qd_mvar = pd_mw / 1e3, qd_mvar / 1e3
    pd_mw *= load_scale; qd_mvar *= load_scale
    net = pp.create_empty_network(sn_mva=sb)
    for i in range(n): pp.create_bus(net, vn_kv=vb)
    pp.create_ext_grid(net, 0, vm_pu=1.0)
    adj = {i: [] for i in range(n)}
    for k, row in enumerate(br):
        f, t = int(row[0]) - 1, int(row[1]) - 1
        li = pp.create_line_from_parameters(net, f, t, length_km=1.0, r_ohm_per_km=row[2], x_ohm_per_km=row[3],
                                            c_nf_per_km=0.0, max_i_ka=99.0)
        adj[f].append((t, li)); adj[t].append((f, li))
    for i in range(1, n): pp.create_load(net, i, p_mw=pd_mw[i], q_mvar=qd_mvar[i])
    parent = -np.ones(n, dtype=int); r = np.zeros(n); x = np.zeros(n); lob = -np.ones(n, dtype=int)
    seen = {0}; queue = [0]
    while queue:
        u = queue.pop(0)
        for v, li in adj[u]:
            if v in seen: continue
            seen.add(v); parent[v] = u; lob[v] = li
            r[v] = net.line.at[li, "r_ohm_per_km"] / zb; x[v] = net.line.at[li, "x_ohm_per_km"] / zb
            queue.append(v)
    assert len(seen) == n, "not connected"
    pd = pd_mw / sb; qd = qd_mvar / sb
    sub = np.zeros(n)
    for j in range(1, n):
        k = j
        while k != 0:
            sub[k] += np.hypot(pd[j], qd[j]); k = parent[k]
    smax = np.full(n, np.inf); smax[1:] = np.maximum(smax_floor_mva / sb, smax_factor * sub[1:])
    return RadialGrid(case, sb, vb, parent, r, x, smax, pd, qd, net, lob)
