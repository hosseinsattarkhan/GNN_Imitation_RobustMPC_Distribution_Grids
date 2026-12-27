"""Open-data scenario generator (hourly): PVGIS PV/wind (Nuremberg), SMARD day-ahead prices, German national load shape.
Split by calendar year (no temporal leakage): train 2019-2021, val 2022, test 2023.  All timestamps UTC.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
SPLITS = {"train": (2019, 2020, 2021), "val": (2022,), "test": (2023,)}


def wind_power_curve(ws10, hub=100.0, alpha=0.25, cut_in=3.0, rated=11.0, cut_out=25.0):
    v = ws10 * (hub / 10.0) ** alpha
    p = np.clip((v ** 3 - cut_in ** 3) / (rated ** 3 - cut_in ** 3), 0, 1)
    p[(v < cut_in) | (v > cut_out)] = 0
    return p


class DayData:
    """Daily scenarios: arrays of shape (n_days, 24)."""
    def __init__(self):
        pv = pd.read_csv(RAW / "pvgis_nuremberg_hourly.csv", index_col=0, parse_dates=True)
        pv.index = pv.index.floor("h")
        price = pd.read_csv(RAW / "price_de_lu_dayahead.csv", index_col=0, parse_dates=True).iloc[:, 0]
        load = pd.read_csv(RAW / "simbench_load_norm_hourly.csv", index_col=0, parse_dates=True).iloc[:, 0]
        df = pd.DataFrame({"pv": pv.pv_w_per_kwp / 1000.0, "wind": wind_power_curve(pv.ws10m.values)}, index=pv.index)
        df["price"] = price.reindex(df.index)
        # load shape: same month-day-hour of SimBench year (2016); weekday alignment not preserved (limitation L-2)
        key = pd.MultiIndex.from_arrays([df.index.month, df.index.day, df.index.hour])
        lk = load.copy(); lk.index = pd.MultiIndex.from_arrays([lk.index.month, lk.index.day, lk.index.hour])
        lk = lk[~lk.index.duplicated()]
        df["load"] = lk.reindex(key).values
        # Default: year-specific German load (scripts/fetch_load.py). GDO_LOAD=simbench restores the single SimBench
        # year used for results E-001..E-026, which repeats identically in train and test. Normalised by the TRAIN-years maximum only.
        if os.environ.get("GDO_LOAD", "de") == "de":
            de = pd.read_csv(RAW / "load_de_hourly.csv", index_col=0, parse_dates=True).iloc[:, 0]
            de = de / de[de.index.year.isin(SPLITS["train"])].max()
            df["load"] = de.reindex(df.index)
        df = df.interpolate(limit=3).dropna()
        df["date"] = df.index.date
        full = df.groupby("date").filter(lambda g: len(g) == 24)
        self.dates = np.array(sorted(set(full["date"])))
        g = full.groupby("date")
        self.pv = np.stack([g.get_group(d)["pv"].values for d in self.dates])
        self.wind = np.stack([g.get_group(d)["wind"].values for d in self.dates])
        self.price = np.stack([g.get_group(d)["price"].values for d in self.dates])
        self.load = np.stack([g.get_group(d)["load"].values for d in self.dates])
        self.years = np.array([d.year for d in self.dates])

    def split(self, name):
        return np.where(np.isin(self.years, SPLITS[name]))[0]

    def day(self, i):
        return dict(pv=self.pv[i], wind=self.wind[i], price=self.price[i], load=self.load[i], date=self.dates[i])
