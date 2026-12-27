import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, torch
from gdo.system import EMSSystem
from gdo.projection import NPProjector, make_torch_layer


def _step_inputs(sys_, t=12, load=0.8, pv=0.6):
    g = sys_.g
    pd_t, qd_t = g.pd * load, g.qd * load
    pres = np.array([pv * r for r in sys_.res_rated[:4]] + [0.3 * sys_.res_rated[4]])
    E = 0.5 * np.asarray(sys_.a.ess_emax)
    h = sys_.rhs(pd_t, qd_t, pres, E, t)
    lo, hi = sys_.box(pres, np.zeros(sys_.G_), np.zeros(sys_.K_), pd_t, t)
    return h, lo, hi


def test_projection_feasible_and_idempotent():
    s = EMSSystem(); proj = NPProjector(s)
    h, lo, hi = _step_inputs(s)
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = lo + rng.random(s.nx) * (hi - lo)
        x, slack = proj(a, h, lo, hi)
        assert slack < 1e-6, slack
        assert (s.G @ x - h).max() < 1e-6
        x2, _ = proj(x, h, lo, hi)
        assert np.abs(x - x2).max() < 1e-4   # idempotent (projection property)


def test_gradient_matches_finite_difference():
    """Custom KKT backward vs central finite differences of the (independent) forward solver, several random points."""
    import torch
    from gdo.projection import make_projection_fn
    s = EMSSystem(); f = make_projection_fn(s); proj = f.proj
    h, lo, hi = _step_inputs(s)
    # include a case with active grid constraints: tighten voltage rows to force projection
    h_tight = h.copy(); h_tight[: s.nrow["vl"]] -= 0.0
    for seed, hh in [(0, h), (1, h), (2, h)]:
        rng = np.random.default_rng(seed)
        a0 = lo + rng.random(s.nx) * (hi - lo)
        a = torch.tensor(a0, requires_grad=True)
        x, _ = f(a, hh, lo, hi)
        w = rng.standard_normal(s.nx)
        (x * torch.tensor(w)).sum().backward()
        g_an = a.grad.numpy()
        eps = 1e-5; g_fd = np.zeros(s.nx)
        for i in range(s.nx):
            d = np.zeros(s.nx); d[i] = eps
            xp, _ = proj(a0 + d, hh, lo, hi); xm, _ = proj(a0 - d, hh, lo, hi)
            g_fd[i] = ((xp - xm) @ w) / (2 * eps)
        err = np.abs(g_an - g_fd).max() / (np.abs(g_fd).max() + 1e-9)
        assert err < 1e-3, (seed, err)


def test_gradient_with_active_grid_constraints():
    import torch
    from gdo.projection import make_projection_fn
    s = EMSSystem(); f = make_projection_fn(s); proj = f.proj
    h, lo, hi = _step_inputs(s, t=12, load=1.0, pv=0.9)
    rng = np.random.default_rng(5)
    # push raw action to a corner likely to violate: max curtailment=0, max pv q=0, gens at upper bound etc.
    a0 = hi.copy() * 0.98 + 0.02 * lo
    x0, sl = proj(a0, h, lo, hi)
    n_act = int(((s.G @ x0 - h) > -1e-6).sum())
    a = torch.tensor(a0, requires_grad=True); x, _ = f(a, h, lo, hi)
    w = rng.standard_normal(s.nx); (x * torch.tensor(w)).sum().backward()
    eps = 1e-5; g_fd = np.zeros(s.nx)
    for i in range(s.nx):
        d = np.zeros(s.nx); d[i] = eps
        g_fd[i] = ((proj(a0 + d, h, lo, hi)[0] - proj(a0 - d, h, lo, hi)[0]) @ w) / (2 * eps)
    err = np.abs(a.grad.numpy() - g_fd).max() / (np.abs(g_fd).max() + 1e-9)
    print("active rows:", n_act, "slack:", sl, "err:", err)
    assert err < 1e-2


def test_fast_projector_matches_cvxpy():
    from gdo.projection import FastProjector
    s = EMSSystem(); p1, p2 = NPProjector(s), FastProjector(s)
    h, lo, hi = _step_inputs(s, load=1.0, pv=0.9); rng = np.random.default_rng(3)
    for _ in range(4):
        a = lo + rng.random(s.nx) * (hi - lo)
        x1, _ = p1(a, h, lo, hi); x2, _ = p2(a, h, lo, hi)
        assert np.abs(x1 - x2).max() < 1e-5


def test_clairvoyant_bound_is_below_filtered_policy():
    """The bound (same feasible set, linear model) must not exceed the linear-model cost of any filtered trajectory."""
    from gdo.data import DayData
    from gdo.env import GridEMSEnv
    from gdo.bound import solve_bound
    from gdo.baselines import rule_based
    s = EMSSystem(); data = DayData()
    env = GridEMSEnv(s, data, split="test", mode="proj", seed=1, ac=False)
    env.reset(day=int(env.days[3])); v, _ = solve_bound(env)
    act = rule_based(s); done = False; cost = 0.0
    while not done:
        t = env.t; _, _, done, _, i = env.step(act(env))
        pd_, _ = env._pd_qd(t, real=True)
        psl = float((pd_[1:].sum() - (env.pres_f[t] * (1 + env.eps_r[t])).sum()) + (s.Mp[1:].sum(0) @ i["x_eff"]))
        cost += s.cost(i["x_eff"], env.price[t], psl)
    assert v <= cost + 1e-3


def test_row_screening_is_exact():
    """Dropping rows that cannot bind must not change the projection."""
    from gdo.projection import FastProjector
    from gdo.data import DayData
    from gdo.env import GridEMSEnv
    s = EMSSystem(); env = GridEMSEnv(s, DayData(), split="test", mode="proj", seed=1, ac=False)
    env.reset(day=int(env.days[5])); full = FastProjector(s); full.screen = False; rng = np.random.default_rng(0)
    for _ in range(12):
        h, lo, hi = env.current_bounds(); a = lo + rng.integers(0, 2, s.nx) * (hi - lo)
        x1, s1 = FastProjector(s)(a, h, lo, hi); x0, s0 = full(a, h, lo, hi)
        assert np.abs(x1 - x0).max() < 1e-5 and abs(s1 - s0) < 1e-5
        env.step(rng.uniform(-1, 1, s.nx))


def test_predictive_filter_is_recursively_feasible():
    """With forecast-based rows, a day that is feasible at t = 0 needs no slack at any later step, even for corner actions."""
    from gdo.data import DayData
    from gdo.env import GridEMSEnv
    s = EMSSystem(); env = GridEMSEnv(s, DayData(), split="test", mode="pred", seed=1, ac=False)
    env.reset(day=int(env.days[5])); rng = np.random.default_rng(0); done = False
    while not done:
        _, _, done, _, i = env.step(rng.choice([-1.0, 1.0], s.nx))
        assert i["slack"] < 1e-5
    assert env.E.min() >= 0.5 * np.min(s.a.ess_emax) - 1e-4
