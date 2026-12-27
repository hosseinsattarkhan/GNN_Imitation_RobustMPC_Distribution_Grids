"""E-038 table on the 92 common days."""
import json
from final_common import OUT
FD = OUT / "filters"; names = {"proj": "one-step", "rsv": "one-step + reserve", "pred": "predictive"}
out = ["# Filter variants (E-038), every 4th day of 2023", "", "| feeder | policy | filter | days | cost EUR/day | violating steps % | fallback steps % | time per step ms |", "|---|---|---|---|---|---|---|---|"]
for g in ("ieee33", "ieee69", "khodr141"):
    for m in ("gat_s0", "rule", "myopic", "mpc8"):
        for f in ("proj", "rsv", "pred"):
            p = FD / f"{g}_{f}_{m}.json"
            if not p.exists(): continue
            r = list(json.loads(p.read_text()).values()); n = len(r)
            out.append(f"| {g} | {m} | {names[f]} | {n} | {sum(x['cost'] for x in r)/n:,.0f} | {100*sum(x['viol'] for x in r)/(24*n):.3f} | {100*sum(x['fb'] for x in r)/(24*n):.3f} | {sum(x['step_ms'] for x in r)/n:.0f} |")
(OUT / "RESULTS_FILTERS.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
