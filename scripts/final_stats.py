"""E-031: full-year 2023 tables. Learned methods averaged over seeds; 95 % CI by 7-day moving-block bootstrap over days
(consecutive days are autocorrelated); Wilcoxon signed-rank. Only grids/methods with all 365 days are reported."""
import json, numpy as np
from scipy.stats import wilcoxon
from final_common import OUT
ED = OUT / "eval"
def load(g, m):
    f = ED / f"{g}_{m}.json"
    if not f.exists(): return None
    r = json.loads(f.read_text())
    if len(r) < 365: return None
    k = sorted(r, key=int)
    return {q: np.array([r[d][q] for d in k], dtype=float) for q in r[k[0]]}
def learned(g, e):
    L = [load(g, f"{e}_s{s}") for s in range(5)]
    return None if any(x is None for x in L) else ({q: np.mean([x[q] for x in L], 0) for q in L[0]}, [x["cost"].mean() for x in L])
def ci(d, B=20000, L=7):
    r = np.random.default_rng(0); n = len(d); st = r.integers(0, n, (B, int(np.ceil(n / L))))
    idx = ((st[:, :, None] + np.arange(L)) % n).reshape(B, -1)[:, :n]
    return np.quantile(d[idx].mean(1), [.025, .975])
out = ["# Full test year 2023 (E-031)", ""]
for g in ("ieee33", "ieee69"):
    M = {n: load(g, n) for n in ("rule", "myopic", "mpc8")}; spread = {}
    for e in ("gat", "mlp"):
        x = learned(g, e)
        if x: M[e], spread[e] = x
    b = load(g, "bound"); M = {k: v for k, v in M.items() if v is not None}
    if b is None or not M: continue
    out += [f"## {g}", "", f"Clairvoyant: linear bound {b['bound'].mean():,.1f}, plan on AC {b['cost'].mean():,.1f} EUR/day, AC violating steps {int(b['viol'].sum())}.", "",
            "| method | cost EUR/day | gap to plan % | gap to bound % | violating steps % | fallback steps | latency ms | seed range |", "|---|---|---|---|---|---|---|---|"]
    for n, v in M.items():
        c = v["cost"].mean(); sr = f"{min(spread[n]):,.0f}-{max(spread[n]):,.0f}" if n in spread else ""
        out.append(f"| {n} | {c:,.1f} | {100*(c/b['cost'].mean()-1):.2f} | {100*(c/b['bound'].mean()-1):.2f} | {100*v['viol'].sum()/(365*24):.3f} | {v['fb'].sum():.1f} | {v['lat_ms'].mean():.1f} | {sr} |")
    out += ["", "| A - B | mean EUR/day | 95 % CI | Wilcoxon p |", "|---|---|---|---|"]
    for a, c in (("gat", "mpc8"), ("gat", "myopic"), ("gat", "rule"), ("gat", "mlp"), ("mlp", "myopic"), ("myopic", "mpc8")):
        if a in M and c in M:
            d = M[a]["cost"] - M[c]["cost"]; lo, hi = ci(d)
            out.append(f"| {a} - {c} | {d.mean():+.1f} | [{lo:+.1f}, {hi:+.1f}] | {wilcoxon(d).pvalue:.2g} |")
    out.append("")
(OUT / "RESULTS_FINAL.md").write_text("\n".join(out)); print("\n".join(out))
