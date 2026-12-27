"""E-032 table: paired with the native 'proj' results of E-030 on the same 92 days (5-seed means)."""
import json, numpy as np
from final_common import OUT, DayData
days = [str(int(d)) for d in DayData().split("test")][::4]
def arr(path, q): r = json.loads(path.read_text()); return np.array([r[d][q] for d in days], float)
def mean(fs, q): return np.mean([arr(f, q) for f in fs], 0)
def row(label, fs, ref=None):
    c = mean(fs, "cost"); v = 100 * mean(fs, "viol").sum() / (24 * len(days)); fb = mean(fs, "fb").sum()
    d = "" if ref is None else f"{c.mean() - ref:+.0f}"
    return f"| {label} | {c.mean():,.0f} | {d} | {v:.3f} | {fb:.1f} |"
out = ["# Filter ablation and zero-shot transfer (E-032), 92 days", "", "| setting | cost EUR/day | minus native | violating steps % | fallback steps |", "|---|---|---|---|---|"]
for g in ("ieee33", "ieee69"):
    nat = [OUT / "eval" / f"{g}_gat_s{k}.json" for k in range(5)]; ref = mean(nat, "cost").mean()
    out.append(row(f"{g} proposed filter", nat))
    for m, lab in (("dalal", "network-only projection then clipping"), ("clip", "device clipping only")):
        out.append(row(f"{g} {lab}", [OUT / "side" / f"{g}_to_{g}_{m}_s{k}.json" for k in range(5)], ref))
    src = "ieee69" if g == "ieee33" else "ieee33"
    out.append(row(f"{g} policy trained on {src}", [OUT / "side" / f"{src}_to_{g}_proj_s{k}.json" for k in range(5)], ref))
(OUT / "RESULTS_SIDE.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
