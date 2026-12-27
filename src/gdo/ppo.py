"""Minimal PPO baseline (GAE, Gaussian over the pre-tanh action, same GATv2 actor as the student) on the unfiltered env with a soft penalty on AC violations
(env mode 'penalty'). Optionally initialised from a behaviour-cloned actor. Used only as a model-free + penalty reference point."""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .nets import Actor, GATEncoder, GraphSpec, mlp
from .env import GridEMSEnv
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)


class ValueNet(nn.Module):
    def __init__(self, spec, hid=64):
        super().__init__(); self.spec = spec; self.enc = GATEncoder(15, 11, hid); self.out = mlp(2 * hid, 1, 128, 2)
    def forward(self, X, g):
        h = self.enc(X, g, self.spec); return self.out(torch.cat([h.mean(1), h.max(1).values], -1)).squeeze(-1)


def ppo_train(sys_, data, iters=60, eps_per_iter=8, seed=0, actor=None, init_std=None, lr=3e-4, gamma=0.995, lam=0.95, clip=0.2, epochs=4, mb=256,
              ent=0.0, verbose=True, penalty_coef=2e5):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    spec = GraphSpec(sys_); actor = actor or Actor(spec, "gat"); vf = ValueNet(spec)
    opt = torch.optim.Adam(list(actor.parameters()) + list(vf.parameters()), lr=lr)
    env = GridEMSEnv(sys_, data, split="train", mode="penalty", noise="gauss", seed=seed, ac=True, penalty_coef=penalty_coef)
    days = data.split("train"); log = []
    for it in range(iters):
        B = dict(X=[], g=[], u=[], lp=[], v=[], r=[], d=[]); ep_cost = []; ep_viol = []
        for _ in range(eps_per_iter):
            env.reset(day=int(rng.choice(days))); done = False; c = 0.0; nv = 0
            while not done:
                X, g = env.graph_obs()
                with torch.no_grad():
                    mu, ls = actor(T(X)[None], T(g)[None]); std = ls.exp(); u = mu + std * torch.randn_like(mu)
                    lp = (-0.5 * ((u - mu) / std) ** 2 - ls).sum(-1); v = vf(T(X)[None], T(g)[None])
                _, r, done, _, info = env.step(torch.tanh(u)[0].numpy().astype(np.float64))
                for k, val in zip(B, (X, g, u[0].numpy(), lp.item(), v.item(), r, float(done))): B[k].append(val)
                c += info["cost"]; nv += 1 - info["feasible"]
            ep_cost.append(c); ep_viol.append(nv)
        # GAE (episodes are fixed-length, concatenated; 'd' marks episode ends)
        r = np.array(B["r"]); v = np.array(B["v"]); d = np.array(B["d"]); adv = np.zeros_like(r); last = 0.0
        for t in reversed(range(len(r))):
            nv_ = 0.0 if d[t] else (v[t + 1] if t + 1 < len(r) else 0.0); nxt = 0.0 if d[t] else last
            delta = r[t] + gamma * nv_ - v[t]; last = delta + gamma * lam * nxt; adv[t] = last
        ret = adv + v; adv_n = (adv - adv.mean()) / (adv.std() + 1e-8); rs = max(ret.std(), 1e-3)
        X, g, u, lp0 = T(np.array(B["X"])), T(np.array(B["g"])), T(np.array(B["u"])), T(np.array(B["lp"]))
        advT, retT = T(adv_n), T(ret / rs); n = len(r)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, mb):
                ix = perm[i:i + mb]; mu, ls = actor(X[ix], g[ix]); std = ls.exp()
                lp = (-0.5 * ((u[ix] - mu) / std) ** 2 - ls).sum(-1); ratio = (lp - lp0[ix]).exp()
                pl = -torch.min(ratio * advT[ix], ratio.clamp(1 - clip, 1 + clip) * advT[ix]).mean()
                vl = F.mse_loss(vf(X[ix], g[ix]), retT[ix]); loss = pl + 0.5 * vl - ent * ls.sum(-1).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(list(actor.parameters()) + list(vf.parameters()), 1.0); opt.step()
        log.append(dict(it=it, cost=float(np.mean(ep_cost)), viol_steps=float(np.mean(ep_viol)), ret=float(np.mean(ret))))
        if verbose and it % 5 == 0: print(f"  ppo it {it} cost {log[-1]['cost']:.0f} viol/ep {log[-1]['viol_steps']:.1f}", flush=True)
    return actor, log
