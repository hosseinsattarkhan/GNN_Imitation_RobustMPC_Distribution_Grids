"""E-003: AC feasibility of the projection layer under adversarial raw actions and worst-case forecast error.
Outputs results/E003_stress_projection.json
"""
import sys, json, pathlib, time; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from gdo.env import GridEMSEnv
from gdo.data import DayData
from gdo.system import make_system

def run(name, mode, noise, action, n_days=20, seed=0, split="test"):
    data = DayData(); s = make_system(name)
    env = GridEMSEnv(s, data, split=split, mode=mode, noise=noise, seed=seed)
    rng = np.random.default_rng(seed); st = dict(n=0, viol_v=0, viol_l=0, viol_sub=0, any_viol=0, fallback=0, diverged=0, vmin=9, vmax=0, cost=[])
    days = rng.choice(env.days, n_days, replace=False)
    for d in days:
        env.reset(day=int(d)); done = False; c = 0
        while not done:
            z = rng.uniform(-1, 1, s.nx) if action == "random" else rng.choice([-1.0, 1.0], s.nx)   # 'corner' = adversarial vertices
            _, r, done, _, i = env.step(z)
            st["n"] += 1; st["viol_v"] += i["v_violation"]; st["viol_l"] += i["l_violation"]; st["viol_sub"] += i["sub_violation"]
            st["any_viol"] += 1 - i["feasible"]; st["fallback"] += i["slack"] > 1e-6; st["diverged"] += i["diverged"]
            st["vmin"] = min(st["vmin"], i["vmin"]); st["vmax"] = max(st["vmax"], i["vmax"]); c += i["cost"]
        st["cost"].append(c)
    st["cost"] = float(np.mean(st["cost"])); 
    for k in ("viol_v", "viol_l", "viol_sub", "any_viol", "fallback", "diverged"): st[k] = float(st[k]) / st["n"]
    return st

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "ieee33"; nd = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    out = {}
    for mode in ("clip", "proj"):
        for noise in ("gauss", "extreme"):
            for action in ("random", "corner"):
                t0 = time.time(); r = run(name, mode, noise, action, n_days=nd); r["sec"] = time.time() - t0
                out[f"{mode}|{noise}|{action}"] = r; print(name, mode, noise, action, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(out, open(ROOT / "results" / "final" / f"stress_{name}.json", "w"), indent=1, default=float)
