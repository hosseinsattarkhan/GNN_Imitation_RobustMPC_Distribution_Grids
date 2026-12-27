"""E-032: filter ablation and zero-shot transfer with the final GAT models, on every 4th day of 2023 (92 days,
same per-day noise as E-030, so 'proj' native results are read from results/final/eval). Resumable."""
import sys, json
from final_common import *
import torch
from gdo.env import GridEMSEnv
from gdo.sac import Agent
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 270
data = DayData(); days = [int(d) for d in data.split("test")][::4]; SD = OUT / "side"; SD.mkdir(exist_ok=True)
jobs = [(g, g, m, k) for g in ("ieee33", "ieee69") for m in ("clip", "dalal") for k in range(5)] + \
       [(a, b, "proj", k) for a, b in (("ieee69", "ieee33"), ("ieee33", "ieee69")) for k in range(5)]
for src, tgt, mode, k in jobs:
    f = SD / f"{src}_to_{tgt}_{mode}_s{k}.json"; res = json.loads(f.read_text()) if f.exists() else {}
    if len(res) == len(days): continue
    if over(budget): break
    s = make_system(tgt); ag = Agent(s, "posthoc", "gat", seed=k); ag.actor.load_state_dict(torch.load(OUT / "models" / f"{src}_gat_s{k}.pt"))
    env = GridEMSEnv(s, data, split="test", mode=mode, noise="gauss")
    for d in days:
        if str(d) in res: continue
        env.reset(day=d, seed=10000 + d); done = False; c = 0.0; v = fb = 0
        while not done:
            _, _, done, _, i = env.step(ag.act(*env.graph_obs(), deterministic=True)); c += i["cost"]; v += int(1 - i["feasible"]); fb += int(i["slack"] > 1e-6)
        res[str(d)] = dict(cost=c, viol=v, fb=fb)
        if over(budget): break
    f.write_text(json.dumps(res))
n = sum(1 for p in SD.glob("*.json") if len(json.loads(p.read_text())) == len(days))
print("complete", n, "/", len(jobs))
