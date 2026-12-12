"""Download the PUBLIC data used by the project (no account needed).

1. National electricity consumption, RTE eCO2mix (Licence Ouverte Etalab):
   consolidated/definitive data (2012 -> ~3 months ago) https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/
   + real-time data for the most recent months  https://odre.opendatasoft.com/explore/dataset/eco2mix-national-tr/
   (column `rte_status`: "definitive" or "real_time"; real-time values are revised later by RTE)
2. ERA5 2 m temperature (hourly) at 32 French weather stations, through the Open-Meteo historical API
   (`models=era5`, ERA5 from Copernicus C3S, CC-BY 4.0): https://open-meteo.com/en/docs/historical-weather-api

Outputs (raw, daily, local time Europe/Paris):
  data/raw/rte_load_daily.csv        Date, load (MW, daily mean), rte_status
  data/raw/era5_t2m_32cities_daily.csv  Date, tas, tasmin, tasmax (mean of the 32 cities) + one column per city
"""
import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# 32 Meteo-France synoptic stations used as a population-weighted proxy of France temperature (thesis setup)
CITIES = {
    "ABBEVILLE": (50.14, 1.83), "SAINT_AUBAN": (44.06, 5.99), "NANCY_ESSEY": (48.69, 6.22), "NANTES": (47.15, -1.61),
    "BALE_MULHOUSE": (47.61, 7.51), "NEVERS": (47.00, 3.11), "BORDEAUX": (44.83, -0.69), "NICE": (43.65, 7.21),
    "BOULOGNE_SUR_MER": (50.73, 1.60), "NIMES": (43.86, 4.41), "BOURGES": (47.06, 2.36), "ORANGE": (44.14, 4.86),
    "BOURG_SAINT_MAURICE": (45.61, 6.76), "PARIS_MONTSOURIS": (48.82, 2.34), "BREST": (48.44, -4.41),
    "PERPIGNAN": (42.74, 2.87), "CAEN": (49.18, -0.46), "RENNES": (48.07, -1.73), "CLERMONT_FERRAND": (45.79, 3.15),
    "DIJON": (47.27, 5.09), "STRASBOURG": (48.55, 7.64), "LE_LUC": (43.38, 6.39), "TARBES": (43.19, 0.00),
    "LILLE": (50.57, 3.10), "TOULOUSE": (43.62, 1.38), "LIMOGES": (45.86, 1.18), "TOURS": (47.44, 0.73),
    "LYON_SATOLAS": (45.73, 5.08), "TRAPPES": (48.77, 2.01), "MARSEILLE": (43.44, 5.22),
    "TROYES_BARBEREY": (48.32, 4.02), "MONTPELLIER": (43.58, 3.96),
}

RTE_URL = ("https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/{ds}/exports/csv"
           "?select=date_heure,consommation&where=consommation%20is%20not%20null&timezone=Europe%2FParis")
RTE_DATASETS = {"definitive": "eco2mix-national-cons-def", "real_time": "eco2mix-national-tr"}
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"


def download_rte() -> pd.DataFrame:
    parts = []
    for status, ds in RTE_DATASETS.items():
        r = requests.get(RTE_URL.format(ds=ds), timeout=600)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), sep=";")
        t = pd.to_datetime(df["date_heure"], utc=True).dt.tz_convert("Europe/Paris")
        df["Date"] = t.dt.tz_localize(None).dt.normalize()
        # complete days only: 48 half-hours (or 96 quarter-hours), DST days have 46/50
        daily = df.groupby("Date")["consommation"].agg(load="mean", n="count").reset_index()
        steps = df.groupby("Date")["date_heure"].nunique()
        daily = daily[daily["n"] >= 0.9 * steps.reindex(daily.Date).values.clip(46, None)]
        daily = daily[daily["n"] >= 44]
        daily["rte_status"] = status
        parts.append(daily[["Date", "load", "rte_status"]])
    out = pd.concat(parts).drop_duplicates("Date", keep="first").sort_values("Date")   # definitive wins
    return out.reset_index(drop=True)


def download_city(name: str, lat: float, lon: float, start: str, end: str) -> pd.Series:
    """One city, cached in data/raw/era5_cities/: an interrupted download resumes, and a later run only fetches the
    days after the last cached complete day (incremental update)."""
    cache = RAW / "era5_cities" / f"{name}.csv"
    old = None
    if cache.exists():
        old = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0].dropna()
        last_full = old.groupby(old.index.normalize()).count().loc[lambda c: c >= 23].index.max()
        old = old[old.index < last_full + pd.Timedelta(days=1)]
        start = (last_full + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if start > end:
            return old
    for attempt in range(60):                  # free API: large requests count heavily in the hourly quota
        r = requests.get(ERA5_URL, params=dict(latitude=lat, longitude=lon, start_date=start, end_date=end,
                                               hourly="temperature_2m", models="era5",
                                               timezone="Europe/Paris"), timeout=300)
        if r.status_code == 200:
            break
        print(f"  {name}: HTTP {r.status_code}, new try in 60 s", flush=True)
        time.sleep(60)
    r.raise_for_status()
    h = r.json()["hourly"]
    s = pd.Series(h["temperature_2m"], index=pd.to_datetime(h["time"]), dtype=float, name=name)
    if old is not None:
        s = pd.concat([old, s.dropna()])
        s = s[~s.index.duplicated(keep="last")]
    cache.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(cache)
    return s


def download_era5(start: str, end: str) -> pd.DataFrame:
    cols = {}
    for name, (lat, lon) in CITIES.items():
        cols[name] = download_city(name, lat, lon, start, end)
        print(f"  {name:<20} ok", flush=True)
    hourly = pd.DataFrame(cols)
    hourly = hourly[hourly.notna().all(axis=1)]          # ERA5 is published with ~5 days delay: drop incomplete hours
    full = hourly.groupby(hourly.index.normalize()).size()
    hourly = hourly[hourly.index.normalize().isin(full[full >= 23].index)]
    mean = hourly.mean(axis=1)
    day = mean.index.normalize()
    out = pd.DataFrame({"tas": mean.groupby(day).mean(), "tasmin": mean.groupby(day).min(),
                        "tasmax": mean.groupby(day).max()})
    out = out.join(hourly.groupby(day).mean().add_prefix("tas_"))
    out.index.name = "Date"
    return out.reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2005-01-01", help="ERA5 start (years before 2012 warm up the smoothed temperatures)")
    ap.add_argument("--end", default=(pd.Timestamp.today() - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                    help="default: today - 5 days (ERA5 publication delay)")
    ap.add_argument("--refresh-rte", action="store_true", help="download the RTE data again (new months)")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    print("RTE eCO2mix ...", flush=True)
    if (RAW / "rte_load_daily.csv").exists() and not a.refresh_rte:
        rte = pd.read_csv(RAW / "rte_load_daily.csv", parse_dates=["Date"])
    else:
        rte = download_rte()
        rte.to_csv(RAW / "rte_load_daily.csv", index=False)
    print(f"  {len(rte)} days {rte.Date.min().date()} -> {rte.Date.max().date()}  "
          f"({(rte.get('rte_status', pd.Series()) == 'real_time').sum()} real-time days)")
    print("ERA5 (Open-Meteo) ...", flush=True)
    era = download_era5(a.start, a.end)
    era.to_csv(RAW / "era5_t2m_32cities_daily.csv", index=False)
    print(f"  {len(era)} days {era.Date.min().date()} -> {era.Date.max().date()}")
