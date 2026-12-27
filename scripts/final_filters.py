"""E-038: one-step filter (from E-030) vs predictive filter vs reserve filter, every 4th day of 2023 (92 days),
GAT seed 0, rule and myopic. Resumable."""
import sys, json
from final_common import *
import torch
from gdo.env import GridEMSEnv
from gdo import baselines as B
from gdo.sac import Agent
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 260
data = DayData(); days = [int(d) for d in data.split("test")][::4]; FD = OUT / "filters"; FD.mkdir(exist_ok=True)
jobs = ([("ieee69", f, m) for m in ("gat_s0", "rule", "myopic") for f in ("rsv", "pred", "proj")]
        + [("khodr141", "proj", "gat_s0"), ("khodr141", "pred", "gat_s0")]
        + [("ieee33", f, "gat_s0") for f in ("rsv", "pred", "proj")]
        + [("ieee69", "pred", "mpc8")])
for g, mode, m in jobs:
    out = FD / f"{g}_{mode}_{m}.json"; res = json.loads(out.read_text()) if out.exists() else {}
    if len(res) == len(days): continue
    if over(budget): break
    s = make_system(g); env = GridEMSEnv(s, data, split="test", mode=mode, noise="gauss")
    if m == "rule": act = B.rule_based(s)
    elif m == "myopic": act = B.mpc(s, 1)
    elif m == "mpc8": act = B.mpc(s, 8)
    else:
        ag = Agent(s, "posthoc", "gat", seed=0); ag.actor.load_state_dict(torch.load(OUT / "models" / f"{g}_gat_s0.pt")); act = lambda e: ag.act(*e.graph_obs(), deterministic=True)
    for d in days:
        if str(d) in res: continue
        env.reset(day=d, seed=10000 + d); done = False; c = 0.0; v = fb = 0; lat = []
        while not done:
            z = act(env); t0 = time.perf_counter(); _, _, done, _, i = env.step(z); lat.append(time.perf_counter() - t0)
            c += i["cost"]; v += int(1 - i["feasible"]); fb += int(i["slack"] > 1e-6)
        res[str(d)] = dict(cost=c, viol=v, fb=fb, step_ms=1e3 * float(np.mean(lat)))
        tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); tmp.replace(out)
        if over(budget): break
    print(g, mode, m, len(res), flush=True)
