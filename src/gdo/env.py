"""Gym-style multi-period energy-management environment on a radial distribution grid.

 - Action z in [-1,1]^nx  ->  raw setpoint a_raw = lo + (z+1)/2 (hi-lo)   (box = device limits, ramps, DR reachability)
 - mode 'proj'    : a_raw projected onto the LinDistFlow polytope (elastic QP)  -> grid-feasible by construction (robust margin)
   mode 'clip'    : only device limits + SoC enforced (grid constraints NOT enforced) -> model-free DRL baseline
   mode 'penalty' : as 'clip', reward additionally penalised for AC violations (soft-penalty baseline)
 - Ground truth = AC power flow (pandapower, Newton-Raphson). Violations are always measured on the AC solution
   with REALISED (noisy) RES/load, never on the linear model.
"""
from __future__ import annotations
import numpy as np, pandapower as pp
import gymnasium as gym
from .system import EMSSystem
from .projection import FastProjector
from .data import DayData


class GridEMSEnv(gym.Env):
    def __init__(self, system: EMSSystem = None, data: DayData = None, split="train", mode="proj",
                 noise="gauss", penalty_coef=2e5, seed=0, vtol=1e-4, ltol=1e-4, cost_scale=1000.0, ac=True):
        self.ac = ac; self.lagr = 0.0
        self.s = system or EMSSystem(); self.data = data or DayData()
        self.mode, self.noise, self.penalty_coef, self.vtol, self.ltol = mode, noise, penalty_coef, vtol, ltol
        self.cost_scale = cost_scale
        self.days = self.data.split(split); self.rng = np.random.default_rng(seed)
        self.proj = FastProjector(self.s)
        if mode in ("pred", "rsv"):
            from .predictive import PredictiveFilter
            self.pred = PredictiveFilter(self.s)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.s.nx,), np.float64)
        n = self.s.g.n
        self.node_dim = self.NODE_DIM
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n * self.node_dim + self.GLOB_DIM,), np.float64)
        g = self.s.g
        self.net = g.net
        self.net.ext_grid.at[self.net.ext_grid.index[0], "vm_pu"] = float(np.sqrt(self.s.u0))   # substation voltage = LinDistFlow u0
        self.load_idx = {int(b): int(i) for i, b in zip(self.net.load.index, self.net.load.bus)}
        self.smax_mva = g.smax * g.sbase_mva
        self._init_state = None

    # ---------------------------------------------------------------- episode
    def reset(self, seed=None, options=None, day=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        i = day if day is not None else int(self.rng.choice(self.days))
        d = self.data.day(i); self.date = d["date"]
        s = self.s
        self.t = 0
        self.price = d["price"]; self.loadf = d["load"]
        pv = np.outer(d["pv"], s.a.pv_rated); wd = np.outer(d["wind"], s.a.wind_rated)
        self.pres_f = np.concatenate([pv, wd], axis=1)            # (T, W) forecast MW
        eps_r = np.zeros_like(self.pres_f); eps_l = np.zeros(s.T)
        if self.noise == "gauss":
            eps_r = np.clip(self.rng.normal(0, s.eps_res / 2.5, self.pres_f.shape), -s.eps_res, s.eps_res)
            eps_l = np.clip(self.rng.normal(0, s.eps_load / 2.5, s.T), -s.eps_load, s.eps_load)
        elif self.noise in ("ar1", "ar1x"):   # hour-to-hour correlated errors (rho = 0.8); "ar1x": twice the std, NOT clipped to the set
            k = 1.0 if self.noise == "ar1" else 2.0
            def ar(shape, sd, rho=0.8):
                e = self.rng.normal(0, sd, shape)
                for h in range(1, shape[0]): e[h] = rho * e[h - 1] + np.sqrt(1 - rho**2) * e[h]
                return e
            eps_r = ar(self.pres_f.shape, k * s.eps_res / 2.5); eps_l = ar((s.T,), k * s.eps_load / 2.5)
            if self.noise == "ar1":
                eps_r = np.clip(eps_r, -s.eps_res, s.eps_res); eps_l = np.clip(eps_l, -s.eps_load, s.eps_load)
            eps_r = np.maximum(eps_r, -1.0)
        elif self.noise == "extreme":   # adversarial corner of the uncertainty box (robustness stress test)
            eps_r = s.eps_res * self.rng.choice([-1.0, 1.0], self.pres_f.shape)
            eps_l = s.eps_load * self.rng.choice([-1.0, 1.0], s.T)
        self.eps_r, self.eps_l = eps_r, eps_l
        self.E = 0.5 * np.asarray(s.a.ess_emax); self.pg_prev = np.zeros(s.G_); self.dr_cum = np.zeros(s.K_)
        self.n_reset = getattr(self, "n_reset", 0) + 1; self.day_key = self.n_reset    # identifies the episode for the predictive filter
        self.u_last = np.ones(s.g.n)
        self.info_hist = []
        return self.observe(), {}

    def _pd_qd(self, t, real=False):
        f = self.loadf[t] * (1 + (self.eps_l[t] if real else 0.0))
        return self.s.g.pd * f, self.s.g.qd * f

    def current_bounds(self):
        s, t = self.s, self.t
        pd, qd = self._pd_qd(t)
        h = s.rhs(pd, qd, self.pres_f[t], self.E, t)
        lo, hi = s.box(self.pres_f[t], self.pg_prev, self.dr_cum, pd, t)
        return h, lo, hi

    # ---------------------------------------------------------------- observation (flat for MLP + graph tensor for GNN)
    NODE_DIM = 15; GLOB_DIM = 11

    def graph_obs(self):
        """Node features (n,15): [pd,qd,u_meas, pres_f(t), E/Emax, pg_prev/Pmax, DR cum, is_gen,is_ess,is_res,is_dr,is_sub,
        pres_f(t+1..t+3)] with powers scaled by n/peak; global (11): price window(t,t+1,t+2,t+4)/100, sin/cos/hh, loadf(t), loadf(t+1..t+3)."""
        s, t, n = self.s, self.t, self.s.g.n
        T = s.T; kP = n / max(s.g.pd.sum(), 1e-9)
        pd, qd = self._pd_qd(t)
        X = np.zeros((n, self.NODE_DIM))
        X[:, 0] = pd * kP; X[:, 1] = qd * kP; X[:, 2] = (self.u_last - 1.0) * 20
        for k, b in enumerate(s.res_bus):
            X[b, 3] += self.pres_f[t, k] * kP; X[b, 9] = 1
            for j in (1, 2, 3): X[b, 11 + j - 1 + 0] += self.pres_f[min(t + j, T - 1), k] * kP
        for k, b in enumerate(s.a.ess_bus): X[b, 4] += self.E[k] / s.a.ess_emax[k]; X[b, 8] = 1
        for k, b in enumerate(s.a.gen_bus): X[b, 5] += self.pg_prev[k] / s.a.gen_pmax[k]; X[b, 7] = 1
        for k, b in enumerate(s.a.dr_bus): X[b, 6] += self.dr_cum[k] * kP; X[b, 10] = 1
        X[0, 14] = 1.0
        hh = t / T
        la = [self.price[min(t + k, T - 1)] / 100.0 for k in (0, 1, 2, 4)]
        lw = [self.loadf[min(t + k, T - 1)] for k in (1, 2, 3)]
        glob = np.array(la + [np.sin(2 * np.pi * hh), np.cos(2 * np.pi * hh), hh, self.loadf[t]] + lw)
        return X, glob

    def observe(self):
        X, glob = self.graph_obs()
        return np.concatenate([X.ravel(), glob])

    # ---------------------------------------------------------------- dynamics
    def _device_clip(self, x, lo, hi):
        """Physical device limits only (used by non-projection modes): box + SoC window."""
        s, sl, a = self.s, self.s.sl, self.s.a
        x = np.clip(x, lo, hi)
        eta, dt = a.ess_eta, s.dt
        emax = np.asarray(a.ess_emax); emin = a.emin_frac * emax
        for k in range(s.S_):
            pc, pdis = x[sl["pch"]][k], x[sl["pdis"]][k]
            En = self.E[k] + dt * (eta * pc - pdis / eta)
            if En > emax[k]: pc = max(0.0, pc - (En - emax[k]) / (eta * dt)); 
            En = self.E[k] + dt * (eta * pc - pdis / eta)
            if En < emin[k]: pdis = max(0.0, pdis - (emin[k] - En) * eta / dt)
            x[sl["pch"]][k] = pc; x[sl["pdis"]][k] = pdis
        return x

    def effective(self, x, t):
        """Applied setpoint: curtailment cannot exceed the REALISED available renewable power."""
        x = np.array(x, dtype=np.float64)
        sl = self.s.sl["curt"]
        x[sl] = np.minimum(x[sl], self.pres_f[t] * (1 + self.eps_r[t]))
        return x

    def lin_flow(self, x, t):
        """Cheap LinDistFlow surrogate (training only; evaluation always uses ac_flow)."""
        s, g = self.s, self.s.g
        pd, qd = self._pd_qd(t, real=True); pres_real = self.pres_f[t] * (1 + self.eps_r[t])
        p = pd.copy(); q = qd.copy()
        for k, b in enumerate(s.res_bus): p[b] -= pres_real[k]
        p += s.Mp @ x; q += s.Mq @ x
        u = s.u0 - 2 * (s.R @ p[1:] + s.X @ q[1:]) - s.gamma_lo
        vm = np.concatenate([[np.sqrt(s.u0)], np.sqrt(np.maximum(u, 1e-3))])
        loading = np.zeros(g.n); P = s.D @ p[1:]; Q = s.D @ q[1:]
        loading[1:] = np.hypot(P, Q) / g.smax[1:]
        return dict(vm=vm, loading=loading, p_slack=float(p[1:].sum() * g.sbase_mva))

    def ac_flow(self, x, t):
        if not self.ac: return self.lin_flow(x, t)
        s, sl, g = self.s, self.s.sl, self.s.g
        pd, qd = self._pd_qd(t, real=True)
        pres_real = self.pres_f[t] * (1 + self.eps_r[t])
        pnet = pd.copy(); qnet = qd.copy()
        inj_p = s.Mp @ x; inj_q = s.Mq @ x                       # controllable parts (curt enters Mp as +curt)
        for k, b in enumerate(s.res_bus): pnet[b] -= pres_real[k]
        pnet += inj_p; qnet += inj_q
        for b, li in self.load_idx.items():
            self.net.load.at[li, "p_mw"] = pnet[b] * g.sbase_mva; self.net.load.at[li, "q_mvar"] = qnet[b] * g.sbase_mva
        try:
            pp.runpp(self.net, init="results" if getattr(self, "_ok", False) else "auto", numba=False, max_iteration=30)
            self._ok = True
        except Exception:
            self._ok = False
            return None
        vm = self.net.res_bus.vm_pu.values.copy()
        pf = np.maximum(np.abs(self.net.res_line.p_from_mw.values + 1j * self.net.res_line.q_from_mvar.values),
                        np.abs(self.net.res_line.p_to_mw.values + 1j * self.net.res_line.q_to_mvar.values))
        lines = self.net.line.index.values
        buses_of_line = np.array([int(g.line_of_bus.tolist().index(l)) for l in lines])
        loading = np.zeros(g.n); loading[buses_of_line] = pf / self.smax_mva[buses_of_line]
        p_slack = float(self.net.res_ext_grid.p_mw.iloc[0])
        return dict(vm=vm, loading=loading, p_slack=p_slack)

    def step(self, z):
        s, sl, t = self.s, self.s.sl, self.t
        z = np.clip(np.asarray(z, dtype=np.float64), -1, 1)
        h, lo, hi = self.current_bounds()
        a_raw = lo + (z + 1) / 2 * (hi - lo)
        slack = 0.0
        if self.mode == "proj":
            x, slack = self.proj(a_raw, h, lo, hi)
        elif self.mode == "pred":
            x, slack = self.pred(self, a_raw)
        elif self.mode == "rsv":
            if t == 0:
                self.E_ref = self.pred.reserve(self)
            h2 = h.copy()
            if self.E_ref is not None:      # last S rows read E - e_lo: tighten e_lo towards the reserve, never beyond what one step can reach
                S = s.S_; e_lo = self.E - h2[-S:]; cap = np.minimum(self.E + s.dt * s.a.ess_eta * np.asarray(s.a.ess_pmax), np.asarray(s.a.ess_emax))
                need = np.minimum(self.E_ref[t + 1] - 1e-6, cap)
                h2[-S:] = self.E - np.maximum(e_lo, need)
            x, slack = self.proj(a_raw, h2, lo, hi)
        elif self.mode == "dalal":
            # Dalal et al. (2018)-style safety layer: correct only the grid constraints G x <= h (device box relaxed), then clip to the box.
            x, slack = self.proj(a_raw, h, -1e2 * np.ones_like(lo), 1e2 * np.ones_like(hi))
            x = self._device_clip(np.asarray(x).copy(), lo, hi)
        else:
            x = self._device_clip(a_raw.copy(), lo, hi)
        xe = self.effective(x, t)
        res = self.ac_flow(xe, t); self.last_res = res
        diverged = res is None
        if diverged:
            vv = ll = 1.0; viol_v = viol_l = 1.0; vmin = 0.0; vmax = 2.0; p_slack = 0.0
            cost = 1e4
        else:
            vm, ld = res["vm"], res["loading"]
            vmin, vmax = vm[1:].min(), vm[1:].max()
            viol_v = float(np.sum(np.maximum(0, np.sqrt(s.umin) - vm[1:]) + np.maximum(0, vm[1:] - np.sqrt(s.umax))))
            viol_l = float(np.sum(np.maximum(0, ld[1:] - 1.0)))
            vv = float(any(vm[1:] < np.sqrt(s.umin) - self.vtol) or any(vm[1:] > np.sqrt(s.umax) + self.vtol))
            ll = float(any(ld[1:] > 1 + self.ltol))
            p_slack = res["p_slack"] / s.g.sbase_mva
            cost = s.cost(xe, self.price[t], p_slack)
            self.u_last = vm
        sub_viol = float(abs(p_slack) > s.a.grid_pmax + 1e-6)
        # state update (physical, uses applied x)
        a = s.a
        self.E = self.E + s.dt * (a.ess_eta * x[sl["pch"]] - x[sl["pdis"]] / a.ess_eta)
        self.pg_prev = x[sl["pg"]].copy(); self.dr_cum = self.dr_cum + x[sl["dr"]]
        reward = -cost / self.cost_scale
        if self.mode == "penalty": reward -= self.penalty_coef * (viol_v + viol_l) / self.cost_scale
        if self.lagr > 0: reward -= self.lagr * (viol_v + viol_l)
        self.t += 1
        done = self.t >= s.T
        info = dict(cost=cost, v_violation=vv, l_violation=ll, sub_violation=sub_viol, viol_v_mag=viol_v, viol_l_mag=viol_l,
                    vmin=vmin, vmax=vmax, slack=slack, diverged=diverged, x=x, h=h, lo=lo, hi=hi, a_raw=a_raw, x_eff=xe,
                    feasible=float(not (vv or ll or sub_viol or diverged)))
        if done and self.mode == "penalty":
            # unfiltered baselines have no terminal-energy / DR-balance enforcement: charge them at a price above the day's maximum (E-018)
            sh = float(np.maximum(0, 0.5 * np.asarray(a.ess_emax) - self.E - 1e-6).sum() + np.abs(self.dr_cum).sum())
            reward -= 300.0 * sh / self.cost_scale
        if done:
            info["terminal_soc_err"] = float(np.maximum(0, 0.5 * np.asarray(a.ess_emax) - self.E - 1e-6).sum())
            info["dr_balance_err"] = float(np.abs(self.dr_cum).sum())
        obs = self.observe() if not done else np.zeros(self.observation_space.shape)
        return obs, reward, done, False, info
