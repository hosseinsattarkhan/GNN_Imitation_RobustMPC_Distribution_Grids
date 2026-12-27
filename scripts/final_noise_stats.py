"""E-036 table: i.i.d. in-set (E-030) vs correlated in-set (ar1) vs correlated out-of-set (ar1x), same 92 days."""
import json, numpy as np
from final_common import OUT, DayData
days = [str(int(d)) for d in DayData().split("test")][::4]
def arr(p, q): r = json.loads(p.read_text()); return np.array([r[d][q] for d in days], float)
out = ["# Forecast-error robustness (E-036), 92 days, no re-tuning", "",
       "| feeder | method | errors | cost EUR/day | violating steps % | fallback steps % | lowest voltage |", "|---|---|---|---|---|---|---|"]
for g in ("ieee33", "ieee69"):
    for m, lab in (("rule", "Rule"), ("myopic", "Myopic"), ("mpc8", "MPC-8"), ("gat", "GAT"), ("mlp", "MLP")):
        names = [f"{m}_s{k}" for k in range(5)] if m in ("gat", "mlp") else [m]
        for n, nl in (("iid", "i.i.d."), ("ar1", "correlated"), ("ar1x", "correlated, out of set")):
            fs = [OUT / "eval" / f"{g}_{x}.json" if n == "iid" else OUT / "noise" / f"{g}_{n}_{x}.json" for x in names]
            if not all(f.exists() and all(d in json.loads(f.read_text()) for d in days) for f in fs): continue
            c = np.mean([arr(f, "cost") for f in fs], 0).mean(); v = np.mean([arr(f, "viol").sum() for f in fs]); fb = np.mean([arr(f, "fb").sum() for f in fs])
            vmin = "" if n == "iid" else f"{min(arr(f, 'vmin').min() for f in fs):.4f}"
            out.append(f"| {g} | {lab} | {nl} | {c:,.0f} | {100 * v / (24 * len(days)):.3f} | {100 * fb / (24 * len(days)):.3f} | {vmin} |")
(OUT / "RESULTS_NOISE.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
