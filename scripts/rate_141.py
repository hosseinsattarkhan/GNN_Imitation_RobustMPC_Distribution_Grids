"""E-037: choose the 141-bus line-rating floor (MVA) on TRAINING days only: smallest smax_floor_mva in a grid such that the
tightened network rows are feasible (zero elastic slack, one-step device box) at every hour of every training day."""
import sys, json
from final_common import *
from gdo.env import GridEMSEnv
import gdo.system as S
data = DayData(); train = [int(d) for d in data.split("train")]; res = {}
for f in [float(v) for v in sys.argv[1:]]:
    S.GRID_CFG["khodr141"]["smax_floor_mva"] = f
    s = S.make_system("khodr141"); env = GridEMSEnv(s, data, split="train", mode="proj", noise="none", ac=False) if False else GridEMSEnv(s, data, split="train", mode="proj", ac=False)
    peak = lambda d: data.day(d)["load"].max() - 1e-3 * data.day(d)["pv"].sum()
    import os
    bad = 0; t0 = time.time(); order = sorted(train, key=peak, reverse=True)[int(os.environ.get("START", 0)):]     # hardest first
    for n, d in enumerate(order):
        env.reset(day=d, seed=1)
        for t in range(24):
            env.t = t; h, lo, hi = env.current_bounds()
            _, slack = env.proj(0.5 * (lo + hi), h, lo, hi)
            if slack > 1e-6: bad += 1
        if bad: break
        if time.time() - t0 > 250: print("time limit after", n, "days"); break
    print(f, "infeasible hours", bad, "days checked", n + 1, "of", len(train), flush=True)
    if not bad: break
