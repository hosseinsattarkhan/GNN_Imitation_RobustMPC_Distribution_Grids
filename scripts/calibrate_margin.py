"""E-004: calibrate the AC-gap margin gamma (in u=|V|^2 units) on TRAIN days only (adversarial corner actions, extreme noise).
gamma = max |u_LinDistFlow(realised injections) - u_AC| (one-sided errors reported separately). Writes results/E004_gamma.json"""
import sys, json, pathlib; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from gdo.env import GridEMSEnv
from gdo.data import DayData
from gdo.system import make_system

def sample_errors(name, gamma, n_days=30, seed=1, split="train"):
    s = make_system(name, gamma_lo=gamma, gamma_hi=gamma); env = GridEMSEnv(s, DayData(), split=split, mode="proj", noise="extreme", seed=seed)
    rng = np.random.default_rng(seed); lo_err, up_err = [], []
    for d in rng.choice(env.days, n_days, replace=False):
        env.reset(day=int(d)); done = False
        while not done:
            t = env.t; z = rng.choice([-1.0, 1.0], s.nx) if rng.random() < 0.5 else rng.uniform(-1, 1, s.nx)
            _, _, done, _, i = env.step(z)
            pd, qd = env._pd_qd(t, real=True); pres = env.pres_f[t] * (1 + env.eps_r[t])
            p = pd.copy(); q = qd.copy()
            for k, b in enumerate(s.res_bus): p[b] -= pres[k]
            p += s.Mp @ i["x_eff"]; q += s.Mq @ i["x_eff"]
            u_lin = s.u0 - 2 * (s.R @ p[1:] + s.X @ q[1:]); u_ac = env.net.res_bus.vm_pu.values[1:] ** 2
            lo_err.append((u_lin - u_ac).max()); up_err.append((u_ac - u_lin).max())
    return float(np.max(lo_err)), float(np.max(up_err)), float(np.quantile(lo_err, 0.99)), float(np.quantile(up_err, 0.99))

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "ieee33"; nd = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    lo, up, lo99, up99 = sample_errors(name, 0.0, n_days=nd)
    out = dict(grid=name, n_days=nd, max_AC_lower_than_lin=lo, max_AC_higher_than_lin=up, q99_lower=lo99, q99_higher=up99,
               gamma_lo=max(lo, 0.0), gamma_hi=max(up, 0.0))
    print(out); json.dump(out, open(ROOT / "results" / f"E004_gamma_{name}.json", "w"), indent=1)
    gp = ROOT / "configs" / "gamma.json"; d = json.loads(gp.read_text()) if gp.exists() else {}
    d[name] = dict(gamma_lo=out["gamma_lo"], gamma_hi=out["gamma_hi"]); gp.write_text(json.dumps(d, indent=1))
