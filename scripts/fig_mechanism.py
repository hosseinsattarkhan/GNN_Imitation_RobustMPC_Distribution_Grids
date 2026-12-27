"""Figure data: one-step vs predictive filter on the 2023 day with most fallbacks (IEEE-69, myopic policy)."""
import json, numpy as np
from final_common import *
from gdo.env import GridEMSEnv
from gdo import baselines as B
r = json.load(open(OUT / "eval" / "ieee69_myopic.json")); d = int(max(r, key=lambda k: (r[k]["fb"], r[k]["viol"])))
data = DayData(); s = make_system("ieee69"); res = dict(day=d, date=str(data.date(d)) if hasattr(data, "date") else None)
for mode in ("proj", "pred"):
    env = GridEMSEnv(s, data, split="test", mode=mode, noise="gauss"); env.reset(day=d, seed=10000 + d); act = B.mpc(s, 1)
    soc, vmin, slack, done = [], [], [], False
    while not done:
        _, _, done, _, i = env.step(act(env)); soc.append(float(env.E.sum() / np.sum(s.a.ess_emax))); vmin.append(float(i["vmin"])); slack.append(float(i["slack"]))
    res[mode] = dict(soc=soc, vmin=vmin, slack=slack)
json.dump(res, open(OUT / "mechanism.json", "w")); print(d, {m: (sum(x > 1e-6 for x in res[m]["slack"]), round(min(res[m]["vmin"]), 4), round(min(res[m]["soc"]), 2)) for m in ("proj", "pred")})
