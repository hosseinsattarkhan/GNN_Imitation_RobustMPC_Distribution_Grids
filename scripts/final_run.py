"""E-030: resumable queue: teacher data -> BC training -> full-year 2023 evaluation. Rerun until it prints ALL DONE.
usage: final_run.py [time_budget_s]. Outputs results/final/{models,eval}."""
import sys, json, subprocess
from final_common import *
import torch, torch.nn.functional as F
from gdo.env import GridEMSEnv
from gdo import baselines as B
from gdo.bound import solve_bound
from gdo.sac import Agent, Replay, T

budget = float(sys.argv[1]) if len(sys.argv) > 1 else 270
import os
GRIDS, ENCS, SEEDS, STEPS = tuple(os.environ.get("GDO_GRIDS", "ieee33,ieee69,khodr141").split(",")), ("gat", "mlp"), range(5), 3000
MD = OUT / "models"; ED = OUT / "eval"; MD.mkdir(exist_ok=True); ED.mkdir(exist_ok=True)
data = DayData(); test = [int(d) for d in data.split("test")][::int(os.environ.get("GDO_EVERY", "1"))]
def stop(msg): print("pause:", msg, flush=True); sys.exit(0)

for g in GRIDS:
    n = len(list(TD.glob(f"{g}_*.npz")))
    if n < len(teacher_jobs(data)):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "final_teacher.py"), g, str(budget - (time.time() - T0))], check=True)
        if len(list(TD.glob(f"{g}_*.npz"))) < len(teacher_jobs(data)) or over(budget - 60): stop("teacher " + g)

SYS = {g: make_system(g) for g in GRIDS}
def replay(g):
    s = SYS[g]; rp = Replay(20000, s.g.n, 15, 11, s.nx, s.G.shape[0])
    for kind, d in teacher_jobs(data):
        D = dict(np.load(TD / f"{g}_{kind}_{d}.npz"))
        for i in range(len(D["r"])): rp.add(**{k: D[k][i] for k in rp.d})
    return rp

for g in GRIDS:
    rp = None
    for enc in ENCS:
        for seed in SEEDS:
            out = MD / f"{g}_{enc}_s{seed}.pt"; ck = MD / f"{g}_{enc}_s{seed}.ckpt"
            if out.exists(): continue
            if over(budget - 40): stop("before training")
            rp = rp or replay(g); torch.manual_seed(seed)
            ag = Agent(SYS[g], "posthoc", enc, seed=seed); opt = torch.optim.Adam(ag.actor.parameters(), lr=1e-3); step = 0
            if ck.exists():
                c = torch.load(ck, weights_only=False); ag.actor.load_state_dict(c["a"]); opt.load_state_dict(c["o"]); ag.rng.bit_generator.state = c["r"]; step = c["s"]
            while step < STEPS:
                b = rp.sample(64, ag.rng); mu, ls = ag.actor(T(b["X"]), T(b["g"]))
                loss = F.mse_loss(torch.tanh(mu), T(b["z"]).clamp(-0.97, 0.97)) + 0.01 * F.mse_loss(ls, torch.full_like(ls, -2.0))
                opt.zero_grad(); loss.backward(); opt.step(); step += 1
                if step % 100 == 0 and step < STEPS and over(budget):
                    torch.save(dict(a=ag.actor.state_dict(), o=opt.state_dict(), r=ag.rng.bit_generator.state, s=step), ck); stop(f"training {out.name} {step}")
            torch.save(ag.actor.state_dict(), out); ck.unlink(missing_ok=True); print("trained", out.name, flush=True)

def run_day(env, act, d):
    env.reset(day=d, seed=10000 + d); done = False; c = 0.0; v = fb = 0; lat = []
    while not done:
        t0 = time.perf_counter(); z = act(env); lat.append(time.perf_counter() - t0)
        _, _, done, _, i = env.step(z); c += i["cost"]; v += int(1 - i["feasible"]); fb += int(i["slack"] > 1e-6)
    return dict(cost=c, viol=v, fb=fb, lat_ms=1e3 * float(np.mean(lat)))

def bound_day(env, d):
    env.reset(day=d, seed=10000 + d); v, X = solve_bound(env)
    if X is None: return dict(bound=None)
    done = False; c = 0.0; viol = 0
    while not done:
        h, lo, hi = env.current_bounds(); _, _, done, _, i = env.step(B.x_to_z(X[env.t], lo, hi)); c += i["cost"]; viol += int(1 - i["feasible"])
    return dict(bound=v, cost=c, viol=viol)

def policy(g, name):
    s = SYS[g]
    if name == "rule": return B.rule_based(s)
    if name == "myopic": return B.myopic_qp(s) if hasattr(B, "myopic_qp") else B.mpc(s, 1)
    if name == "mpc8": return B.mpc(s, 8)
    enc, seed = name.split("_s"); ag = Agent(s, "posthoc", enc, seed=int(seed)); ag.actor.load_state_dict(torch.load(MD / f"{g}_{name}.pt"))
    return lambda e: ag.act(*e.graph_obs(), deterministic=True)

METHODS = ["rule", "bound"] + [f"{e}_s{k}" for e in ENCS for k in SEEDS] + ["myopic", "mpc8"]
for g in GRIDS:            # one feeder completely before the next
    for name in METHODS:
        f = ED / f"{g}_{name}.json"; res = json.loads(f.read_text()) if f.exists() else {}
        if all(str(d) in res for d in test): continue
        if over(budget - 15): stop("before eval")
        env = GridEMSEnv(SYS[g], data, split="test", mode="proj", noise="gauss"); act = None if name == "bound" else policy(g, name)
        for d in test:     # every 4th day first
            if str(d) in res: continue
            res[str(d)] = bound_day(env, d) if name == "bound" else run_day(env, act, d)
            tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); tmp.replace(f)     # save every day
            if over(budget): break
        print(g, name, len(res), flush=True)
print("ALL DONE" if all(set(map(str, test)) <= set(json.loads((ED / f"{g}_{n}.json").read_text())) for g in GRIDS for n in METHODS) else "pause: evaluation incomplete")
