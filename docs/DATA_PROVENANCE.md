# Data provenance & licences (redistribution check before the GitHub release)

| File | Source | Licence / terms | Notes |
|---|---|---|---|
| `data/raw/pvgis_nuremberg_hourly.csv` | PVGIS v5.3 (EC JRC), SARAH-2/ERA5, 1 kWp, 35° tilt, south, 14 % loss | EU JRC reuse policy (free, attribution) | timestamps :10 UTC → floored to hour |
| `data/raw/price_de_lu_dayahead.csv` | Energy-Charts API / SMARD.de, bidding zone DE-LU | CC BY 4.0 Bundesnetzagentur \| SMARD.de | 2023 at 15-min → hourly mean |
| `data/raw/simbench_load_norm_hourly.csv` | SimBench `1-MV-urban--0-sw` aggregate load | ODbL 1.0 (SimBench) — attribution + share-alike for derived DB | normalised to peak |
Network: pandapower `case33bw` (Baran & Wu 1989 feeder). Re-download: `python scripts/fetch_data.py`.
**Before upload:** confirm each licence text, add citations (SimBench: Meinecke et al. 2020; PVGIS; SMARD), mint Zenodo DOI for the final results bundle.
| `data/raw/load_de_hourly.csv` (optional) | Energy-Charts public_power, Germany | CC BY 4.0, attribution to Energy-Charts.info | national load, not a feeder profile |
