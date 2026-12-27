"""SAC with optional differentiable feasibility projection.  Variants (see docs/03_experiment_protocol.md):
  diffproj : proposed - actor gradient flows through the exact KKT projection; critic sees executed (projected) action
  posthoc  : env projects (non-differentiable safety filter); critic sees the raw action, no gradient through the layer
  clip     : model-free SAC, only device limits enforced (grid constraints ignored)
  penalty  : clip + soft penalty on AC violations in the reward
  lagr     : clip + Lagrangian penalty with dual ascent on the violation
Encoders: 'gat' (GATv2, type-shared heads) or 'mlp'."""
from __future__ import annotations
import json, time, copy, pathlib
import numpy as np, torch, torch.nn.functional as F
from .env import GridEMSEnv
from .nets import Actor, Critic, GraphSpec
from .projection import make_projection_fn

torch.set_num_threads(1)
ENV_MODE = dict(diffproj="proj", posthoc="proj", clip="clip", penalty="penalty", lagr="clip")


class Replay:
    def __init__(self, cap, n, nf, ng, nx, m):
        z = lambda *s: np.zeros(s, dtype=np.float32)
        self.d = dict(X=z(cap, n, nf), g=z(cap, ng), z=z(cap, nx), xe=z(cap, nx), a=z(cap, nx), r=z(cap), X2=z(cap, n, nf), g2=z(cap, ng), done=z(cap),
                      h=z(cap, m), lo=z(cap, nx), hi=z(cap, nx), h2=z(cap, m), lo2=z(cap, nx), hi2=z(cap, nx))
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, **kw):
        for k, v in kw.items(): self.d[k][self.i] = v
        self.i = (self.i + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, B, rng):
        idx = rng.integers(0, self.n, B)
        return {k: v[idx] for k, v in self.d.items()}


def T(x): return torch.as_tensor(x, dtype=torch.float32)


class Agent:
    def __init__(self, sys_, variant="diffproj", enc="gat", lr=3e-4, gamma=0.99, tau=0.005, hid=64, seed=0, init_alpha=0.02, ent_scale=1.0):
        torch.manual_seed(seed); self.rng = np.random.default_rng(seed)
        self.sys, self.variant, self.gamma, self.tau = sys_, variant, gamma, tau
        self.spec = GraphSpec(sys_)
        self.actor = Actor(self.spec, enc, hid)
        self.q1, self.q2 = Critic(self.spec, enc, hid), Critic(self.spec, enc, hid)
        self.q1t, self.q2t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.log_alpha = torch.full((1,), float(np.log(init_alpha)), requires_grad=True)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_ent = -ent_scale * sys_.nx
        self.proj_fn = make_projection_fn(sys_) if variant == "diffproj" else None
        self.n_upd = 0; self.actor_delay = 0

    # ---- action helpers
    @staticmethod
    def a_raw(z, lo, hi): return lo + (z + 1) / 2 * (hi - lo)

    def act(self, X, glob, deterministic=False):
        with torch.no_grad():
            z, _ = self.actor.sample(T(X)[None], T(glob)[None], deterministic)
        return z[0].numpy().astype(np.float64)

    def _proj_batch(self, a_raw, h, lo, hi, grad):
        xs = []
        for i in range(a_raw.shape[0]):
            a = a_raw[i].double()
            if grad: x, _ = self.proj_fn(a, h[i], lo[i], hi[i])
            else:
                with torch.no_grad(): x, _ = self.proj_fn(a, h[i], lo[i], hi[i])
            xs.append(x.float())
        return torch.stack(xs)

    def bc_pretrain(self, rp, steps=1500, batch=64, lr=1e-3, std_target=-2.0, verbose=True):
        """Behaviour cloning of the MPC teacher: tanh(mu) -> z_teacher, log_std -> std_target."""
        opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        for i in range(steps):
            b = rp.sample(batch, self.rng); mu, ls = self.actor(T(b["X"]), T(b["g"]))
            zt = T(b["z"]).clamp(-0.97, 0.97)
            loss = F.mse_loss(torch.tanh(mu), zt) + 0.01 * F.mse_loss(ls, torch.full_like(ls, std_target))
            opt.zero_grad(); loss.backward(); opt.step()
            if verbose and (i + 1) % 500 == 0: print(f"  BC step {i+1} loss {loss.item():.4f}", flush=True)
        return loss.item()

    def _soft(self):
        with torch.no_grad():
            for q, qt_ in ((self.q1, self.q1t), (self.q2, self.q2t)):
                for p, pt in zip(q.parameters(), qt_.parameters()): pt.mul_(1 - self.tau).add_(self.tau * p)

    def update(self, b, bd=None, bc_w=0.0):
        X, g, z, xe, ar, r, X2, g2, done = [T(b[k]) for k in ("X", "g", "z", "xe", "a", "r", "X2", "g2", "done")]
        alpha = self.log_alpha.exp().detach()
        crit_in = (lambda a_raw, x: x) if self.variant == "diffproj" else (lambda a_raw, x: a_raw)
        with torch.no_grad():
            z2, lp2 = self.actor.sample(X2, g2)
            lo2, hi2 = T(b["lo2"]), T(b["hi2"]); ar2 = self.a_raw(z2, lo2, hi2)
            x2 = self._proj_batch(ar2.double(), b["h2"].astype(np.float64), b["lo2"].astype(np.float64), b["hi2"].astype(np.float64), False) if self.variant == "diffproj" else ar2
            c2 = crit_in(ar2, x2)
            qt = torch.min(self.q1t(X2, g2, c2), self.q2t(X2, g2, c2)) - alpha * lp2
            y = r + self.gamma * (1 - done) * qt
        cin = xe if self.variant == "diffproj" else ar
        lq = F.mse_loss(self.q1(X, g, T(cin)), y) + F.mse_loss(self.q2(X, g, T(cin)), y)
        self.opt_q.zero_grad(); lq.backward(); self.opt_q.step()
        # actor
        self.n_upd += 1
        if self.n_upd <= self.actor_delay:
            self._soft(); return dict(lq=lq.item(), la=0.0, alpha=alpha.item(), q=0.0)
        zn, lp = self.actor.sample(X, g)
        lo, hi = T(b["lo"]), T(b["hi"]); arn = self.a_raw(zn, lo, hi)
        if self.variant == "diffproj":
            xn = self._proj_batch(arn, b["h"].astype(np.float64), b["lo"].astype(np.float64), b["hi"].astype(np.float64), True); cn = xn
        else: cn = arn
        qn = torch.min(self.q1(X, g, cn), self.q2(X, g, cn))
        if bc_w > 0 and bd is not None:      # TD3+BC-style: normalised Q term + behaviour-cloning anchor on teacher samples
            lam = 1.0 / (qn.abs().mean().detach() + 1e-6)
            mu_d, _ = self.actor(T(bd["X"]), T(bd["g"]))
            bc = F.mse_loss(torch.tanh(mu_d), T(bd["z"]).clamp(-0.97, 0.97))
            la = (alpha * lp).mean() - lam * qn.mean() + bc_w * bc
        else: la = (alpha * lp - qn).mean()
        self.opt_a.zero_grad(); la.backward(); self.opt_a.step()
        lal = -(self.log_alpha * (lp.detach() + self.target_ent)).mean()
        self.opt_al.zero_grad(); lal.backward(); self.opt_al.step()
        self._soft()
        return dict(lq=lq.item(), la=la.item(), alpha=alpha.item(), q=qn.mean().item())


def make_env(sys_, data, split, variant, seed, noise="gauss", ac=None):
    mode = ENV_MODE[variant]
    return GridEMSEnv(sys_, data, split=split, mode=mode, noise=noise, seed=seed, ac=(variant in ("clip", "penalty", "lagr") if ac is None else ac))


def evaluate(act_fn, sys_, data, split, days, mode, noise="gauss", seed=123, time_it=True):
    """act_fn(env)->z. Always AC-validated. Returns dict of metrics."""
    env = GridEMSEnv(sys_, data, split=split, mode=mode, noise=noise, seed=seed, ac=True)
    m = dict(cost=[], viol=[], vv=[], lv=[], fb=[], vmag=[], soc=[], dr=[], lat=[]); n = 0
    for d in days:
        env.reset(day=int(d)); done = False; c = 0.0; v = []
        while not done:
            t0 = time.perf_counter(); z = act_fn(env); lat = time.perf_counter() - t0
            _, r, done, _, i = env.step(z)
            c += i["cost"]; v.append(1 - i["feasible"]); m["vv"].append(i["v_violation"]); m["lv"].append(i["l_violation"])
            m["fb"].append(float(i["slack"] > 1e-6)); m["vmag"].append(i["viol_v_mag"] + i["viol_l_mag"]); m["lat"].append(lat)
        m["cost"].append(c); m["viol"] += v; m["soc"].append(i["terminal_soc_err"]); m["dr"].append(i["dr_balance_err"])
    out = dict(cost_mean=float(np.mean(m["cost"])), cost_std=float(np.std(m["cost"])), viol_rate=float(np.mean(m["viol"])),
               v_viol_rate=float(np.mean(m["vv"])), l_viol_rate=float(np.mean(m["lv"])), fallback_rate=float(np.mean(m["fb"])),
               viol_mag=float(np.mean(m["vmag"])), soc_err=float(np.mean(m["soc"])), dr_err=float(np.mean(m["dr"])),
               lat_ms_mean=1e3 * float(np.mean(m["lat"])), lat_ms_p95=1e3 * float(np.quantile(m["lat"], 0.95)), n_days=len(days),
               per_day_cost=[float(c) for c in m["cost"]])
    return out


def train(sys_, data, variant="diffproj", enc="gat", episodes=200, upe=8, batch=32, warmup=10, seed=0, tag=None, out_dir="results/runs",
          eval_every=25, val_days=6, penalty=None, verbose=True, demo=None, bc_steps=0, init_alpha=0.02, ent_scale=1.0, warmup_random=True, actor_delay=0, val_at_start=True, bc_w=0.0, actor_lr=3e-4):
    ag = Agent(sys_, variant, enc, seed=seed, init_alpha=init_alpha, ent_scale=ent_scale)
    for g_ in ag.opt_a.param_groups: g_['lr'] = actor_lr
    env = make_env(sys_, data, "train", variant, seed)
    nx, n, m = sys_.nx, sys_.g.n, sys_.G.shape[0]
    rp = Replay(60000, n, env.NODE_DIM, env.GLOB_DIM, nx, m)
    tag = tag or f"{variant}_{enc}_s{seed}"; out = pathlib.Path(out_dir) / tag; out.mkdir(parents=True, exist_ok=True)
    val = np.random.default_rng(999).choice(data.split("val"), val_days, replace=False)
    rp_demo = None
    if demo:
        import glob
        for f in sorted(glob.glob(demo)):
            D = np.load(f)
            for i in range(len(D["r"])): rp.add(**{k: D[k][i] for k in rp.d})
        rp_demo = Replay(rp.n + 1, n, env.NODE_DIM, env.GLOB_DIM, nx, m); rp_demo.d = {k: v[:rp.n].copy() for k, v in rp.d.items()}; rp_demo.n = rp.n
        if verbose: print(f"[{tag}] loaded {rp.n} teacher transitions", flush=True)
        if bc_steps: ag.bc_pretrain(rp, bc_steps)
        ag.actor_delay = actor_delay
        warmup = 0
    log = []; best = (1e18, None); lam = 50.0; t_start = time.time(); rng = ag.rng
    if demo and bc_steps and val_at_start:
        ev = evaluate(lambda e: ag.act(*e.graph_obs(), deterministic=True), sys_, data, "val", val, ENV_MODE[variant])
        best = (ev["cost_mean"] + 20000.0 * ev["viol_rate"], copy.deepcopy(ag.actor.state_dict())); torch.save(best[1], out / "actor_best.pt")
        if verbose: print(f"[{tag}] BC init val cost {ev['cost_mean']:.0f} viol {ev['viol_rate']:.3f}", flush=True)
    for ep in range(episodes):
        obs, _ = env.reset(); done = False; ep_r = 0; ep_viol = 0; ep_cost = 0
        if variant == "lagr": env.lagr = lam
        while not done:
            X, g = env.graph_obs(); h, lo, hi = env.current_bounds()
            z = rng.uniform(-1, 1, nx) if ep < warmup else ag.act(X, g)
            _, r, done, _, info = env.step(z)
            if done: X2, g2, h2, lo2, hi2 = X, g, h, lo, hi
            else: X2, g2 = env.graph_obs(); h2, lo2, hi2 = env.current_bounds()
            rp.add(X=X, g=g, z=z, xe=info["x"], a=info["a_raw"], r=r, X2=X2, g2=g2, done=float(done), h=h, lo=lo, hi=hi, h2=h2, lo2=lo2, hi2=hi2)
            ep_r += r; ep_viol += info["viol_v_mag"] + info["viol_l_mag"]; ep_cost += info["cost"]
        if variant == "lagr": lam = float(np.clip(lam + 20.0 * ep_viol, 0.0, 3000.0))
        stats = {}
        if ep >= warmup:
            for _ in range(upe): stats = ag.update(rp.sample(batch, rng), rp_demo.sample(batch, rng) if rp_demo is not None else None, bc_w)
        rec = dict(ep=ep, ret=ep_r, cost=ep_cost, viol_mag=ep_viol, lam=lam, t=time.time() - t_start, **stats)
        if (ep + 1) % eval_every == 0 or ep == episodes - 1:
            mode = ENV_MODE[variant]
            ev = evaluate(lambda e: ag.act(*e.graph_obs(), deterministic=True), sys_, data, "val", val, mode)
            score = ev["cost_mean"] + 20000.0 * ev["viol_rate"]
            rec.update(val_cost=ev["cost_mean"], val_viol=ev["viol_rate"], val_score=score)
            if score < best[0]:
                best = (score, copy.deepcopy(ag.actor.state_dict())); torch.save(best[1], out / "actor_best.pt")
            if verbose: print(f"[{tag}] ep {ep+1} val cost {ev['cost_mean']:.0f} viol {ev['viol_rate']:.3f} score {score:.0f} ({rec['t']:.0f}s)", flush=True)
        log.append(rec)
        json.dump(log, open(out / "train_log.json", "w"))
    ag.actor.load_state_dict(best[1])
    return ag, log
