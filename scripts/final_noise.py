"""E-036: correlated (ar1) and correlated out-of-set (ar1x) forecast errors, every 4th day of 2023 (92 days),
same trained models and margins (nothing re-tuned). Resumable. Compare with the gauss results of E-030."""
import sys, json
from final_common import *
import torch
from gdo.env import GridEMSEnv
from gdo import baselines as B
from gdo.sac import Agent
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 260
data = DayData(); days = [int(d) for d in data.split("test")][::4]; ND = OUT / "noise"; ND.mkdir(exist_ok=True)
METHODS = ["rule"] + [f"{e}_s{k}" for e in ("gat", "mlp") for k in range(5)] + ["myopic", "mpc8"]
jobs = [(g, n, m) for g in ("ieee33", "ieee69") for m in METHODS for n in ("ar1", "ar1x")]
def policy(s, g, m):
    if m == "rule": return B.rule_based(s)
    if m == "myopic": return B.mpc(s, 1)
    if m == "mpc8": return B.mpc(s, 8)
    e, k = m.split("_s"); ag = Agent(s, "posthoc", e, seed=int(k)); ag.actor.load_state_dict(torch.load(OUT / "models" / f"{g}_{m}.pt"))
    return lambda env: ag.act(*env.graph_obs(), deterministic=True)
for g, n, m in jobs:
    f = ND / f"{g}_{n}_{m}.json"; res = json.loads(f.read_text()) if f.exists() else {}
    if len(res) == len(days): continue
    if over(budget): break
    s = make_system(g); env = GridEMSEnv(s, data, split="test", mode="proj", noise=n); act = policy(s, g, m)
    for d in days:
        if str(d) in res: continue
        env.reset(day=d, seed=10000 + d); done = False; c = 0.0; v = fb = 0; vmin = 2.0
        while not done:
            _, _, done, _, i = env.step(act(env)); c += i["cost"]; v += int(1 - i["feasible"]); fb += int(i["slack"] > 1e-6); vmin = min(vmin, float(i["vmin"]))
        res[str(d)] = dict(cost=c, viol=v, fb=fb, vmin=vmin)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); tmp.replace(f)
        if over(budget): break
print("complete", sum(len(json.loads(p.read_text())) == len(days) for p in ND.glob("*.json")), "/", len(jobs))
