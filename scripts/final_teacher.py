"""E-029: MPC-8 teacher data, one file per day (resumable). usage: final_teacher.py grid [time_budget_s]"""
import sys
from final_common import *
from gdo.env import GridEMSEnv
from gdo import baselines as B
grid = sys.argv[1]; budget = float(sys.argv[2]) if len(sys.argv) > 2 else 270
data = DayData(); s = make_system(grid); env = GridEMSEnv(s, data, split="train", mode="proj", noise="gauss", ac=False); mpc = B.mpc(s, 8)
jobs = teacher_jobs(data)
for kind, d in jobs:
    out = TD / f"{grid}_{kind}_{d}.npz"
    if out.exists(): continue
    if over(budget): break
    env.reset(day=d, seed=50000 + d + (7000 if kind == "dart" else 0)); nr = np.random.default_rng(900 + d); recs = []; done = False
    while not done:
        X, g = env.graph_obs(); h, lo, hi = env.current_bounds(); z = mpc(env)
        ze = np.clip(z + 0.3 * nr.standard_normal(z.shape), -1, 1) if kind == "dart" else z
        _, r, done, _, info = env.step(ze)
        if done: X2, g2, h2, lo2, hi2 = X, g, h, lo, hi
        else: X2, g2 = env.graph_obs(); h2, lo2, hi2 = env.current_bounds()
        recs.append(dict(X=X, g=g, z=z, xe=info["x"], a=info["a_raw"], r=r, X2=X2, g2=g2, done=float(done), h=h, lo=lo, hi=hi, h2=h2, lo2=lo2, hi2=hi2))
    np.savez_compressed(out, **{k: np.array([q[k] for q in recs], dtype=np.float32) for k in recs[0]})
print(grid, "teacher days:", len(list(TD.glob(f"{grid}_*.npz"))), "/", len(jobs))
