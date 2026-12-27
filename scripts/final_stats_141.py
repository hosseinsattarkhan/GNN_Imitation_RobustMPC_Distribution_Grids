"""E-035b: 141-bus with the re-rated lines (floor 1.2 MVA), every 4th day of 2023 (92 days), one-step filter."""
import json, numpy as np
from final_common import OUT, DayData
days = [str(int(d)) for d in DayData().split("test")][::4]
L = lambda m: json.loads((OUT / "eval" / f"khodr141_{m}.json").read_text())
def get(m, q):
    if m in ("gat", "mlp"): return np.mean([[L(f"{m}_s{s}")[d][q] for d in days] for s in range(5)], 0)
    r = L(m); return np.array([r[d][q] for d in days], float)
b = L("bound"); ok = [i for i, d in enumerate(days) if b[d]["bound"] is not None]; lin = np.mean([b[days[i]]["bound"] for i in ok])
def ci(a, B=20000, Lb=2):
    r = np.random.default_rng(0); n = len(a); st = r.integers(0, n, (B, int(np.ceil(n / Lb))))
    return np.quantile(a[((st[:, :, None] + np.arange(Lb)) % n).reshape(B, -1)[:, :n]].mean(1), [.025, .975])
out = ["# 141-bus, 92 days, one-step filter", "", f"days with a clairvoyant value: {len(ok)}/{len(days)}; bound mean {lin:,.0f}", "",
       "| method | cost EUR/day | gap to bound % | violating steps % | fallback steps % |", "|---|---|---|---|---|"]
C = {}
for m in ("rule", "myopic", "mpc8", "gat", "mlp"):
    c = C[m] = get(m, "cost"); out.append(f"| {m} | {c.mean():,.0f} | {100*(c[ok].mean()/lin-1):.2f} | {100*get(m,'viol').sum()/(24*len(days)):.3f} | {100*get(m,'fb').sum()/(24*len(days)):.3f} |")
out += ["", "| A - B | mean EUR/day | 95 % CI |", "|---|---|---|"]
for a, c in (("gat", "mpc8"), ("gat", "myopic"), ("gat", "mlp")):
    d = C[a] - C[c]; lo, hi = ci(d); out.append(f"| {a} - {c} | {d.mean():+.0f} | [{lo:+.0f}, {hi:+.0f}] |")
(OUT / "RESULTS_141.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
