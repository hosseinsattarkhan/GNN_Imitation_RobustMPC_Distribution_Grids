"""Fetch hourly German load 2019-2023 (Energy-Charts public_power, CC BY 4.0) -> load_de_hourly.csv.
Retries on server errors and caches each year, so rerunning resumes where it stopped.
Inside the project (scripts/fetch_load.py) output goes to data/raw/; elsewhere, next to this file."""
import json, time, urllib.request, urllib.error
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data" / "raw"
DEST = RAW if HERE.name == "scripts" and RAW.is_dir() else HERE
CACHE = DEST / "load_cache"
CACHE.mkdir(exist_ok=True)
OUT = DEST / "load_de_hourly.csv"

def get(url, tries=8):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:   # HTTPError is a URLError
            code = getattr(e, "code", None)
            if (code is not None and code != 429 and code < 500) or k == tries - 1:
                raise
            wait = min(30 * (k + 1), 180)
            print(f"  server problem ({code or e}); retry {k + 1}/{tries - 1} in {wait}s", flush=True)
            time.sleep(wait)

parts = []
for y in range(2019, 2024):
    f = CACHE / f"{y}.json"
    if f.exists():
        d = json.loads(f.read_text())
    else:
        d = get(f"https://api.energy-charts.info/public_power?country=de&start={y}-01-01&end={y}-12-31")
        f.write_text(json.dumps(d))
        time.sleep(10)
    load = next(p["data"] for p in d["production_types"] if p["name"] == "Load")
    parts.append(pd.Series(load, index=pd.to_datetime(d["unix_seconds"], unit="s"), dtype=float))
    print(y, len(load), flush=True)
s = pd.concat(parts)
s = s[~s.index.duplicated()].sort_index().resample("1h").mean()   # UTC
s.name = "load_mw"
s.to_csv(OUT)
print("saved", OUT, s.shape, "missing hours:", int(s.isna().sum()))
