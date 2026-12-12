"""Build the daily France dataset (load + temperature + calendar features) from PUBLIC data only.

Run `python src/download_public.py` first (RTE eCO2mix + ERA5). Output: data/france_daily.parquet and .csv (for R).

Features reproduce the daily GAM of H. Filahi's PhD thesis (EDF R&D / Ecole Polytechnique, 2024):
  Tliss (exponential smoothing 0.998), Tliss_11 (0.915), heating / cooling degrees (14.9 / 19 degC),
  position in year, day of week, public holidays and the days around them, and calendar break periods
  (`rupture`, rebuilt from open rules in src/breaks.py).
"""
import argparse
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from breaks import make_breaks

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def exp_smooth(x, theta: float) -> np.ndarray:
    """T_s[i] = theta * T_s[i-1] + (1 - theta) * T[i]  (thermal inertia of buildings)."""
    out = np.asarray(x, dtype=float).copy()
    for i in range(1, len(out)):
        out[i] = theta * out[i - 1] + (1 - theta) * out[i]
    return out


def build(country: str = "FR", tz: str = "Europe/Paris") -> pd.DataFrame:
    load = pd.read_csv(RAW / "rte_load_daily.csv", parse_dates=["Date"])
    met = pd.read_csv(RAW / "era5_t2m_32cities_daily.csv", parse_dates=["Date"], usecols=["Date", "tas", "tasmin", "tasmax"])
    met = met.sort_values("Date").reset_index(drop=True)
    # smoothed temperatures on the full ERA5 series (starts years before the load: no warm-up effect)
    met["Tliss"] = exp_smooth(met["tas"], 0.998)
    met["Tliss_11"] = exp_smooth(met["tas"], 0.915)

    df = load.merge(met, on="Date", how="inner")

    years = range(df["Date"].dt.year.min() - 1, df["Date"].dt.year.max() + 2)
    hol = {pd.Timestamp(d) for d in holidays.country_holidays(country, years=years)}
    df["holiday"] = df["Date"].isin(hol).astype(int)
    near = {d + pd.Timedelta(days=k) for d in hol for k in (-1, 1)}
    df["near_holiday"] = (df["Date"].isin(near) & (df["holiday"] == 0)).astype(int)

    df["dow"] = df["Date"].dt.day_of_week          # 0 = Monday
    df["weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = df["Date"].dt.month
    df["posan"] = (df["Date"].dt.day_of_year - 1) / 365.25
    df["trend"] = (df["Date"] - df["Date"].min()).dt.days / 365.25
    df["hdd"] = np.clip(14.9 - df["Tliss_11"], 0, None)
    df["cdd"] = np.clip(df["Tliss_11"] - 19.0, 0, None)
    df = df.merge(make_breaks(df["Date"], tz=tz), on="Date", how="left")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/france_daily.parquet")
    a = ap.parse_args()
    df = build()
    df.to_parquet(a.out, index=False)
    df.assign(Date=df.Date.dt.strftime("%Y-%m-%d")).to_csv(a.out.with_suffix(".csv"), index=False)
    print(df.shape, df["Date"].min().date(), "->", df["Date"].max().date())
