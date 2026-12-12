"""Calendar "break" periods (ruptures) for electricity-demand models, for any country.

Demand drops in periods where economic activity slows down for reasons that weather cannot explain
(Christmas shutdown, summer holidays) and shifts slightly with daylight-saving time (evening lighting).
French utilities model them with 11 classes. This module rebuilds them from open, documented rules:

  class 0  winter, standard time (reference)
  class 1  from the Monday after the spring DST switch to the start of the summer weeks
  class 5-9  `summer_weeks` Monday-Sunday weeks; the first one contains `summer_anchor` (2 August in France)
  class 10 from the end of the summer weeks to the autumn DST switch (included)
  class 2  from the last Friday on or before 22 December to 23 December
  class 3  24 -> 30 December
  class 4  31 December -> first Sunday of January

Countries without DST: classes 1/10 are replaced by fixed dates (`spring_start`, `autumn_end`).
Country-specific extra periods (Ramadan, Chinese New Year, Golden Week...) are passed as `extra_periods`.
Public holidays come from the `holidays` package (100+ countries) and are handled separately as day features.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NAMES = {0: "winter", 1: "spring_summer_time", 2: "pre_christmas", 3: "christmas_week", 4: "new_year",
         5: "summer_w1", 6: "summer_w2", 7: "summer_w3", 8: "summer_w4", 9: "summer_w5", 10: "autumn_summer_time"}


def dst_switches(year: int, tz: str) -> tuple[date, date] | None:
    """Dates (local) of the spring and autumn clock changes, or None if the zone has no DST that year."""
    z = ZoneInfo(tz)
    days = [date(year, 1, 1) + timedelta(d) for d in range(366 if year % 4 == 0 else 365)]
    off = [datetime(d.year, d.month, d.day, 12, tzinfo=z).utcoffset() for d in days]
    ch = [days[i] for i in range(1, len(days)) if off[i] != off[i - 1]]
    if len(ch) < 2:
        return None
    return ch[0], ch[-1]


def monday_of_week(d: date) -> date:
    return d - timedelta(d.weekday())


def make_breaks(dates, tz: str = "Europe/Paris", summer_weeks: int = 5, summer_anchor: str = "08-02",
                christmas: bool = True, spring_start: str = "04-01", autumn_end: str = "10-31",
                extra_periods: dict[str, list[tuple[str, str]]] | None = None) -> pd.DataFrame:
    """Return a DataFrame (Date, rupture, rupture_name) for the given dates.

    summer_weeks : number of Monday-Sunday summer shutdown weeks (0 for none, e.g. Germany is weak, Italy strong)
    summer_anchor: MM-DD contained in the first summer week
    extra_periods: {"ramadan": [("2019-05-06", "2019-06-03"), ...]} -> new classes 11, 12, ...
    """
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    out = pd.Series(0, index=idx, dtype=int)
    for y in sorted(set(idx.year)):
        sw = dst_switches(y, tz)
        spring, autumn = sw if sw else (date.fromisoformat(f"{y}-{spring_start}"), date.fromisoformat(f"{y}-{autumn_end}"))
        s1 = spring + timedelta(1) if sw else spring                     # Monday after the switch (switch is a Sunday)
        if summer_weeks:
            w0 = monday_of_week(date.fromisoformat(f"{y}-{summer_anchor}"))
            w_end = w0 + timedelta(7 * summer_weeks - 1)
        else:
            w0 = w_end = date(y, 7, 31)
        _set(out, s1, w0 - timedelta(1), 1)
        _set(out, w_end + timedelta(1), autumn, 10)
        for k in range(summer_weeks):
            _set(out, w0 + timedelta(7 * k), w0 + timedelta(7 * k + 6), 5 + min(k, 4))
        if christmas:
            d24 = date(y, 12, 24)
            d22 = date(y, 12, 22)
            fri = d22 - timedelta((d22.weekday() - 4) % 7)                 # last Friday on or before 22 December
            _set(out, fri, date(y, 12, 23), 2)
            _set(out, d24, date(y, 12, 30), 3)
            _set(out, date(y, 12, 31), date(y, 12, 31), 4)
            j1 = date(y, 1, 1)
            _set(out, j1, j1 + timedelta((6 - j1.weekday()) % 7), 4)       # until the first Sunday of January
    names = {**NAMES}
    for k, (name, periods) in enumerate((extra_periods or {}).items(), start=11):
        names[k] = name
        for a, b in periods:
            _set(out, date.fromisoformat(a), date.fromisoformat(b), k)
    return pd.DataFrame({"Date": idx, "rupture": out.values, "rupture_name": out.map(names).values})


def _set(s: pd.Series, a: date, b: date, k: int) -> None:
    m = (s.index >= pd.Timestamp(a)) & (s.index <= pd.Timestamp(b))
    s[m] = k


def discover_breaks(dates, residuals, min_effect: float | None = None, direction: str = "down") -> pd.DataFrame:
    """Data-driven discovery: mean residual of a weather + weekday + smooth-season model for each week of the year.

    Weeks where demand is systematically BELOW the model (activity shutdowns) are candidate break periods.
    Returns one row per ISO week with the mean residual, its standard error across years, and a `break` flag when
    the effect exceeds `min_effect` (default: 2 x the median standard error) and 2 standard errors.
    direction: "down" (shutdowns only, default) or "both".
    """
    df = pd.DataFrame({"Date": pd.to_datetime(dates), "res": np.asarray(residuals, float)})
    iso = df["Date"].dt.isocalendar()
    df["week"], df["year"] = iso.week.astype(int), iso.year.astype(int)
    per_year = df.groupby(["year", "week"])["res"].mean().unstack(0)
    w = pd.DataFrame({"mean": per_year.mean(1), "se": per_year.std(1) / np.sqrt(per_year.count(1))})
    thr = min_effect if min_effect is not None else 2 * w["se"].median()
    effect = -w["mean"] if direction == "down" else w["mean"].abs()
    w["break"] = effect > np.maximum(thr, 2 * w["se"])
    return w
