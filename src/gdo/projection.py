"""Elastic differentiable projection:  x* = argmin 1/2||W(x-a)||^2 + rho 1's  s.t. G x - E s <= h, lo<=x<=hi, s>=0.
Exact-penalty: for rho large and non-empty feasible set, s*=0 (hard feasibility). s*>0 flags a fallback event.
 - project_np : cvxpy / Clarabel (non-differentiable, used by env, oracle and tests)
 - DiffProjection : torch layer via cvxpylayers (implicit differentiation of the KKT/conic optimality system)
"""
from __future__ import annotations
import numpy as np, cvxpy as cp


class _Prob:
    def __init__(self, sys_, rho=1e3, scale=None):
        self.sys, self.rho = sys_, rho
        nx, G = sys_.nx, sys_.G
        m, ns = G.shape[0], sys_.n_soft
        self.m, self.ns = m, ns
        E = np.zeros((m, ns)); E[:ns, :ns] = np.eye(ns)
        self.scale = np.ones(nx) if scale is None else scale
        self.x = cp.Variable(nx); self.s = cp.Variable(ns, nonneg=True)
        self.a = cp.Parameter(nx); self.h = cp.Parameter(m); self.lo = cp.Parameter(nx); self.hi = cp.Parameter(nx)
        w = 1.0 / self.scale
        obj = 0.5 * cp.sum_squares(cp.multiply(w, self.x - self.a)) + rho * cp.sum(self.s)
        cons = [G @ self.x - E @ self.s <= self.h, self.x >= self.lo, self.x <= self.hi]
        self.problem = cp.Problem(cp.Minimize(obj), cons)


def default_scale(sys_):
    a, sl = sys_.a, sys_.sl
    sc = np.ones(sys_.nx)
    sc[sl["pg"]] = a.gen_pmax; sc[sl["qg"]] = 0.436 * np.asarray(a.gen_pmax)
    sc[sl["pch"]] = a.ess_pmax; sc[sl["pdis"]] = a.ess_pmax
    sc[sl["dr"]] = a.dr_frac * np.array([sys_.g.pd[b] for b in a.dr_bus])
    sc[sl["curt"]] = np.asarray(sys_.res_rated); sc[sl["qw"]] = 0.436 * np.asarray(sys_.res_rated)
    return sc


class NPProjector:
    def __init__(self, sys_, rho=1e3):
        self.p = _Prob(sys_, rho, default_scale(sys_))

    def __call__(self, a_raw, h, lo, hi):
        p = self.p
        p.a.value, p.h.value, p.lo.value, p.hi.value = a_raw, h, lo, hi
        try:
            p.problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
        except Exception:
            p.problem.solve(solver=cp.OSQP, eps_abs=1e-9, eps_rel=1e-9, max_iter=200000)
        x = np.clip(p.x.value, lo, hi)
        self.last = dict(s=p.s.value.copy(), lam=np.asarray(p.problem.constraints[0].dual_value).copy(),
                         mu_lo=np.asarray(p.problem.constraints[1].dual_value).copy(),
                         mu_hi=np.asarray(p.problem.constraints[2].dual_value).copy())
        return x, float(p.s.value.sum())


def make_torch_layer(sys_, rho=1e3):
    import torch
    from cvxpylayers.torch import CvxpyLayer
    p = _Prob(sys_, rho, default_scale(sys_))
    layer = CvxpyLayer(p.problem, parameters=[p.a, p.h, p.lo, p.hi], variables=[p.x, p.s])
    return layer


# ---------------------------------------------------------------------------------------------
# Exact implicit differentiation (OptNet-style KKT) -- own implementation, validated vs finite differences.
# cvxpylayers/diffcp(SCS) returned an inaccurate Jacobian on this problem (see docs/EXPERIMENT_LOG.md, E-002).
# ---------------------------------------------------------------------------------------------
def kkt_vjp(sys_, proj: NPProjector, x, g, h, lo, hi, tol=1e-6, ptol=1e-5):
    """Vector-Jacobian product  g^T dx*/da  for the projection (gradient wrt the raw action only).
    Active set = rows with positive multiplier and zero slack (rows with s>0 are 'soft' and drop out)."""
    G, nx = sys_.G, sys_.nx
    last = proj.last
    lam, s = last["lam"], np.zeros(sys_.G.shape[0]); s[: sys_.n_soft] = last["s"]
    act_G = np.where((lam > tol) & (s < 1e-9) & ((G @ x - h) > -ptol))[0]
    act_lo = np.where((last["mu_lo"] > tol) & ((x - lo) < ptol))[0]
    act_hi = np.where((last["mu_hi"] > tol) & ((hi - x) < ptol))[0]
    Ahat = np.vstack([G[act_G], -np.eye(nx)[act_lo], np.eye(nx)[act_hi]])
    Q = np.diag(1.0 / (proj.scale if hasattr(proj, 'scale') else proj.p.scale) ** 2)
    k = Ahat.shape[0]
    K = np.block([[Q, Ahat.T], [Ahat, np.zeros((k, k))]])
    rhs = np.concatenate([g, np.zeros(k)])
    sol = np.linalg.lstsq(K, rhs, rcond=1e-10)[0]
    u = sol[:nx]
    return Q @ u


def make_projection_fn(sys_, rho=1e3):
    """Returns f(a_raw[torch], h, lo, hi [np]) -> (x[torch], slack[float]) with exact KKT backward wrt a_raw."""
    import torch
    proj = FastProjector(sys_, rho)

    class _F(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, h, lo, hi):
            x, slack = proj(a.detach().double().numpy(), h, lo, hi)
            ctx.save_for_backward(torch.as_tensor(x)); ctx.hlh = (h, lo, hi); ctx.slack = slack
            ctx.last = {k: v.copy() for k, v in proj.last.items()}
            return torch.as_tensor(x, dtype=a.dtype)

        @staticmethod
        def backward(ctx, grad):
            (x,) = ctx.saved_tensors; h, lo, hi = ctx.hlh
            proj.last = ctx.last
            ga = kkt_vjp(sys_, proj, x.numpy(), grad.detach().double().numpy(), h, lo, hi)
            return torch.as_tensor(ga, dtype=grad.dtype), None, None, None

    def f(a, h, lo, hi):
        x = _F.apply(a, h, lo, hi)
        return x, None
    f.proj = proj
    return f


# ---------------------------------------------------------------------------------------------
# Fast projector: same QP as _Prob but through the Clarabel API directly (no cvxpy canonicalisation, ~10x faster).
# ---------------------------------------------------------------------------------------------
def binding_rows(G, h, lo, hi):
    """Exact row screening: row i can only bind if its maximum over the box [lo, hi] exceeds h_i."""
    return np.where(np.maximum(G * lo, G * hi).sum(1) > h - 1e-9)[0]


class FastProjector:
    def __init__(self, sys_, rho=1e3):
        import clarabel, scipy.sparse as sp
        self.cl, self.sp = clarabel, sp
        self.sys, self.rho = sys_, rho
        nx, G = sys_.nx, sys_.G; m, ns = G.shape[0], sys_.n_soft
        self.nx, self.m, self.ns = nx, m, ns
        self.scale = default_scale(sys_)
        Q = 1.0 / self.scale ** 2
        self.P = sp.csc_matrix(sp.block_diag([sp.diags(Q), sp.csc_matrix((ns, ns))]))
        E = np.zeros((m, ns)); E[:ns, :ns] = np.eye(ns)
        rows = [np.hstack([G, -E]),                                        # G x - E s <= h
                np.hstack([-np.eye(nx), np.zeros((nx, ns))]),             # -x <= -lo
                np.hstack([np.eye(nx), np.zeros((nx, ns))]),              #  x <= hi
                np.hstack([np.zeros((ns, nx)), -np.eye(ns)])]             # -s <= 0
        self.A = sp.csc_matrix(np.vstack(rows))
        self.Q = Q
        self.cones = [clarabel.NonnegativeConeT(self.A.shape[0])]
        st = clarabel.DefaultSettings(); st.verbose = False
        st.tol_gap_abs = st.tol_gap_rel = 1e-9; st.tol_feas = 1e-9
        self.settings = st
        self.last = {}

    screen = True

    def __call__(self, a_raw, h, lo, hi):
        nx, m, ns = self.nx, self.m, self.ns
        if not self.screen:
            keep, A, cones = np.arange(m), self.A, self.cones
            soft = np.arange(ns); b = np.concatenate([h, -lo, hi, np.zeros(ns)]); P = self.P
        else:
            keep = binding_rows(self.sys.G, h, lo, hi)
            soft = keep[keep < ns]; nk, nsk = len(keep), len(soft)
            sp = self.sp; I = sp.identity(nx, format="csr")
            E = sp.csr_matrix((np.ones(nsk), (np.arange(nsk), np.arange(nsk))), shape=(nk, nsk))   # soft rows come first
            A = sp.bmat([[sp.csr_matrix(self.sys.G[keep]), -E], [-I, None], [I, None],
                         [None, -sp.identity(nsk)]] if nsk else [[sp.csr_matrix(self.sys.G[keep])], [-I], [I]], format="csc")
            P = sp.block_diag([sp.diags(self.Q), sp.csc_matrix((nsk, nsk))], format="csc")
            b = np.concatenate([h[keep], -lo, hi, np.zeros(nsk)])
            cones = [self.cl.NonnegativeConeT(A.shape[0])]
        nk, nsk = len(keep), len(soft)
        q = np.concatenate([-self.Q * a_raw, np.full(nsk, self.rho)])
        sol = self.cl.DefaultSolver(P, q, A, b, cones, self.settings).solve()
        y = np.array(sol.x); z = np.array(sol.z)
        x = np.clip(y[:nx], lo, hi)
        s = np.zeros(ns); s[soft] = np.maximum(y[nx:], 0.0)
        lam = np.zeros(m); lam[keep] = z[:nk]
        self.last = dict(s=s, lam=lam, mu_lo=z[nk:nk + nx], mu_hi=z[nk + nx:nk + 2 * nx])
        self.status = str(sol.status)
        return x, float(s.sum())
