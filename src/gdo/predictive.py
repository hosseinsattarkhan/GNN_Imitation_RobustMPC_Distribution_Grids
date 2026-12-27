"""Predictive feasibility filter (recursive feasibility).

At step t the proposed setpoint a_t is projected onto the set of x_t that admit a continuation x_{t+1..T-1}
satisfying all tightened network rows, device boxes, ramps, storage window and demand-response balance for the
rest of the day. The tightened rows depend only on forecasts and on the device state, so if this set is non-empty
at t = 0 the tail of the previous solution is feasible at t + 1: the problem stays feasible all day.
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp, clarabel
from .projection import binding_rows


class PredictiveFilter:
    def __init__(self, sys_, rho=1e3, eps_future=1e-4):
        from .projection import default_scale
        self.s, self.rho, self.eps = sys_, rho, eps_future
        self.Q = (1.0 / np.asarray(default_scale(sys_), dtype=np.float64)) ** 2
        self.set = clarabel.DefaultSettings(); self.set.verbose = False
        self.backup, self.n_backup = (None, -1, None), 0

    def reserve(self, env):
        """Once per day (t = 0): a low-energy safe trajectory E_ref[0..T]; the one-step filter keeps E >= E_ref."""
        x = self(env, np.zeros(self.s.nx), min_energy=True)
        return x

    def __call__(self, env, a_raw, min_energy=False):
        s = self.s; a = s.a; t = env.t; H = s.T - t; nx, S, sl, dt = s.nx, s.S_, s.sl, s.dt
        ng = s.G.shape[0] - 2 * S; base = a.dr_frac * np.array([s.g.pd[b] for b in a.dr_bus])
        pgmax, ramp = np.asarray(a.gen_pmax), np.asarray(a.gen_ramp); eta = a.ess_eta
        N = H * nx; blocks, rhs, soft = [], [], []
        def put(k, M):                      # matrix acting on x_{t+k}
            M = sp.csr_matrix(M); Z = lambda n: sp.csr_matrix((M.shape[0], n))
            return sp.hstack([Z(k * nx), M, Z((H - k - 1) * nx)], format="csr")
        lob, hib = [], []
        for k in range(H):
            tau = t + k; pd, qd = env._pd_qd(tau); pf = env.pres_f[tau]
            lo, hi = s.box(pf, np.zeros(s.G_), np.zeros(s.K_), pd, tau); lo, hi = np.array(lo), np.array(hi)
            lo[sl["pg"]] = 0; hi[sl["pg"]] = pgmax; lo[sl["dr"]] = -base; hi[sl["dr"]] = base
            for key in ("pch", "pdis"): lo[sl[key]] = 0; hi[sl[key]] = a.ess_pmax
            if k == 0:                      # actual state enters the first box exactly as in the one-step filter
                _, lo0, hi0 = env.current_bounds(); lo, hi = np.array(lo0), np.array(hi0)
            h = s.rhs(pd, qd, pf, np.zeros(S), tau)
            keep = binding_rows(s.G[:ng], h[:ng], lo, hi)
            if len(keep): blocks.append(put(k, s.G[keep])); rhs.append(h[keep]); soft.append(True)
            lob.append(lo); hib.append(hi)
        nsoft = sum(b.shape[0] for b in blocks)
        lo, hi = np.concatenate(lob), np.concatenate(hib)
        I = sp.identity(N, format="csr")
        blocks += [-I, I]; rhs += [-lo, hi]
        cum = lambda M: [sp.hstack([M] * (k + 1) + [sp.csr_matrix(M.shape)] * (H - k - 1), format="csr") for k in range(H)]
        R = sp.lil_matrix((S, nx)); D = sp.lil_matrix((s.K_, nx)); Pg = sp.lil_matrix((s.G_, nx))
        for j in range(S): R[j, sl["pch"].start + j] = dt * eta; R[j, sl["pdis"].start + j] = -dt / eta
        for j in range(s.K_): D[j, sl["dr"].start + j] = 1
        for j in range(s.G_): Pg[j, sl["pg"].start + j] = 1
        R, D, Pg = R.tocsr(), D.tocsr(), Pg.tocsr()
        for k, (Ek, Ck) in enumerate(zip(cum(R), cum(D))):
            h = s.rhs(*env._pd_qd(t + k), env.pres_f[t + k], np.zeros(S), t + k)
            e_hi, e_lo = h[ng:ng + S], -h[ng + S:]
            blocks += [Ek, -Ek, Ck, -Ck]
            cmax = (s.T - (t + k) - 1) * base
            rhs += [e_hi - env.E, env.E - e_lo, cmax - env.dr_cum, cmax + env.dr_cum]
            if k:                           # ramps between consecutive planned steps
                d = put(k, Pg) - put(k - 1, Pg); blocks += [d, -d]; rhs += [ramp, ramp]
        A = sp.vstack(blocks, format="csr"); b = np.concatenate(rhs)
        qd_ = np.full(N, self.eps); qd_[:nx] = self.Q
        q = np.zeros(N); q[:nx] = -self.Q * a_raw
        if min_energy:      # LP: minimise total stored energy over the day subject to all constraints
            c = np.zeros(N)
            for k in range(H): c[k * nx:(k + 1) * nx] = (H - k) * np.asarray(R.sum(0)).ravel()
            d = np.full(N, self.eps)
            sol = clarabel.DefaultSolver(sp.diags(d, format="csc"), c, A.tocsc(), b, [clarabel.NonnegativeConeT(A.shape[0])], self.set).solve()
            y = np.array(sol.x)
            if str(sol.status) not in ("Solved", "AlmostSolved"): return None
            E = [env.E.copy()]
            for k in range(H): E.append(E[-1] + R @ y[k * nx:(k + 1) * nx])
            return np.array(E)
        # phase 1: hard constraints (exact whenever a safe continuation exists; no penalty weight involved)
        cones = [clarabel.NonnegativeConeT(A.shape[0])]; Ac = A.tocsc()
        for reg in (self.eps, 1e-2):        # second attempt is better conditioned
            d = qd_.copy(); d[nx:] = reg
            sol = clarabel.DefaultSolver(sp.diags(d, format="csc"), q, Ac, b, cones, self.set).solve()
            self.status = str(sol.status); y = np.array(sol.x)
            if self.status in ("Solved", "AlmostSolved") and np.max(A @ y - b) < 1e-6:
                self.backup = (env.day_key, t + 1, y[nx:])
                return np.clip(y[:nx], lob[0], hib[0]), 0.0
        # numerical failure: apply the safe tail of the previous solution (recursive feasibility)
        key, tb, tail = self.backup
        if key == env.day_key and tb == t and len(tail) == N and np.max(A @ tail - b) < 1e-6:
            self.status = "backup"; self.backup = (key, t + 1, tail[nx:]); self.n_backup += 1
            return np.clip(tail[:nx], lob[0], hib[0]), 0.0
        # phase 2: the set is empty - elastic relaxation of the network rows only
        E = sp.vstack([sp.identity(nsoft), sp.csr_matrix((A.shape[0] - nsoft, nsoft))]) if nsoft else sp.csr_matrix((A.shape[0], 0))
        A2 = sp.bmat([[A, -E], [None, -sp.identity(nsoft)]] if nsoft else [[A]], format="csc")
        b2 = np.concatenate([b, np.zeros(nsoft)])
        P = sp.block_diag([sp.diags(qd_), sp.csc_matrix((nsoft, nsoft))], format="csc")
        sol = clarabel.DefaultSolver(P, np.concatenate([q, np.full(nsoft, self.rho)]), A2, b2, [clarabel.NonnegativeConeT(A2.shape[0])], self.set).solve()
        y = np.array(sol.x); self.status = str(sol.status)
        return np.clip(y[:nx], lob[0], hib[0]), float(np.maximum(y[N:], 0).sum()) if nsoft else 0.0
