"""Policy/critic networks: GATv2 encoder with impedance edge features + type-shared asset heads (topology transferable)."""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

TYPES = ["pg", "qg", "pch", "pdis", "dr", "curt", "qw"]


def asset_buses(sys_):
    a = sys_.a
    return dict(pg=a.gen_bus, qg=a.gen_bus, pch=a.ess_bus, pdis=a.ess_bus, dr=a.dr_bus, curt=sys_.res_bus, qw=sys_.res_bus)


class GraphSpec:
    """Static graph tensors for a feeder (edge_index, normalised impedance edge features, action<->node maps)."""
    def __init__(self, sys_):
        g = sys_.g; n = g.n
        src = list(range(1, n)); dst = [int(g.parent[i]) for i in src]
        self.ei = torch.tensor([src + dst, dst + src], dtype=torch.long)
        rr = g.r[1:] / (g.r[1:].max() + 1e-12); xx = g.x[1:] / (g.x[1:].max() + 1e-12)
        ss = np.minimum(g.smax[1:] / g.pd.sum(), 5.0)
        ea = np.stack([rr, xx, ss], 1)
        self.ea = torch.tensor(np.concatenate([ea, ea]), dtype=torch.float32)
        self.n = n; self.sys = sys_
        self.buses = {k: torch.tensor(v, dtype=torch.long) for k, v in asset_buses(sys_).items()}
        self.sl = sys_.sl
        self.scale = torch.tensor(np.maximum(__import__("gdo.projection", fromlist=["x"]).default_scale(sys_), 1e-6), dtype=torch.float32)
        self._cache = {}

    def batch_graph(self, B):
        if B not in self._cache:
            n, E = self.n, self.ei.shape[1]
            off = (torch.arange(B) * n).repeat_interleave(E)
            self._cache[B] = (self.ei.repeat(1, B) + off.unsqueeze(0), self.ea.repeat(B, 1))
        return self._cache[B]


class GATEncoder(nn.Module):
    def __init__(self, node_in, glob_in, hid=64, layers=3, heads=4):
        super().__init__()
        self.inp = nn.Linear(node_in + glob_in, hid)
        self.convs = nn.ModuleList([GATv2Conv(hid, hid // heads, heads=heads, edge_dim=3, add_self_loops=True) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.hid = hid

    def forward(self, X, glob, spec: GraphSpec):
        B, n, _ = X.shape
        h = F.elu(self.inp(torch.cat([X, glob.unsqueeze(1).expand(-1, n, -1)], -1))).reshape(B * n, -1)
        ei, ea = spec.batch_graph(B)
        for conv, nm in zip(self.convs, self.norms):
            h = nm(h + F.elu(conv(h, ei, ea)))
        return h.reshape(B, n, -1)


def mlp(i, o, hid=128, layers=2):
    mods = []; d = i
    for _ in range(layers): mods += [nn.Linear(d, hid), nn.ReLU()]; d = hid
    return nn.Sequential(*mods, nn.Linear(d, o))


class Actor(nn.Module):
    """Outputs mean / log-std of the pre-tanh Gaussian over the action vector z-space (nx dims)."""
    def __init__(self, spec: GraphSpec, enc="gat", hid=64, node_in=15, glob_in=11):
        super().__init__()
        self.spec, self.enc_type, self.nx = spec, enc, spec.sys.nx
        if enc == "gat":
            self.enc = GATEncoder(node_in, glob_in, hid)
            self.heads = nn.ModuleDict({k: mlp(2 * hid, 2, 64, 2) for k in TYPES})
        else:
            self.net = mlp(spec.n * node_in + glob_in, 2 * self.nx, 256, 2)
        self.node_in, self.glob_in = node_in, glob_in

    def forward(self, X, glob):
        B = X.shape[0]
        if self.enc_type == "gat":
            h = self.enc(X, glob, self.spec); pool = h.mean(1)
            mu = torch.zeros(B, self.nx); ls = torch.zeros(B, self.nx)
            for k in TYPES:
                idx = self.spec.buses[k]; hk = torch.cat([h[:, idx], pool.unsqueeze(1).expand(-1, len(idx), -1)], -1)
                o = self.heads[k](hk); sl = self.spec.sl[k]
                mu[:, sl] = o[..., 0]; ls[:, sl] = o[..., 1]
        else:
            o = self.net(torch.cat([X.reshape(B, -1), glob], -1)); mu, ls = o[:, :self.nx], o[:, self.nx:]
        return mu, ls.clamp(-5, 1.5)

    def sample(self, X, glob, deterministic=False):
        mu, ls = self(X, glob)
        if deterministic: u = mu; logp = torch.zeros(X.shape[0])
        else:
            std = ls.exp(); u = mu + std * torch.randn_like(mu)
            logp = (-0.5 * ((u - mu) / std) ** 2 - ls - 0.9189385).sum(-1)
        z = torch.tanh(u)
        logp = logp - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return z, logp


class Critic(nn.Module):
    """Q(s,x): action scattered to the buses where assets sit, GATv2 over the feeder, pooled -> MLP."""
    def __init__(self, spec: GraphSpec, enc="gat", hid=64, node_in=15, glob_in=11):
        super().__init__()
        self.spec, self.enc_type = spec, enc
        if enc == "gat":
            self.enc = GATEncoder(node_in + len(TYPES), glob_in, hid)
            self.out = mlp(2 * hid, 1, 128, 2)
        else:
            self.net = mlp(spec.n * node_in + glob_in + spec.sys.nx, 1, 256, 2)

    def forward(self, X, glob, x):
        B = X.shape[0]; xs = x / self.spec.scale
        if self.enc_type == "gat":
            A = torch.zeros(B, self.spec.n, len(TYPES))
            for j, k in enumerate(TYPES):
                A[:, self.spec.buses[k], j] = A[:, self.spec.buses[k], j] + xs[:, self.spec.sl[k]]
            h = self.enc(torch.cat([X, A], -1), glob, self.spec)
            return self.out(torch.cat([h.mean(1), h.max(1).values], -1)).squeeze(-1)
        return self.net(torch.cat([X.reshape(B, -1), glob, xs], -1)).squeeze(-1)
