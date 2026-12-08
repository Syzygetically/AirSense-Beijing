"""Historical context for the chatbot from the 2013-2017 record.

Two questions are answered from ``data/interim/stations.parquet``: where
a value sits in the distribution of the same calendar window (same day
of year +/- N days, all four years) for one station or for the city
median, and what a given historical day looked like (daily means, the
daily AQI from 24-h averages, hours in the heavy categories).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from airsense.config import DataSpec
from airsense.data.load import read_interim
from airsense.features.aqi import aqi, category, primary_pollutants
from airsense.stack.skill import HEAVY_PM25

log = logging.getLogger(__name__)

PERCENTILES = (10, 25, 50, 75, 90)
TARGET = "PM2.5"


class HistoricalContext:
    def __init__(self, stations: pd.DataFrame, spec: DataSpec) -> None:
        self.spec = spec
        cols = ["time", "station", *spec.pollutants]
        table = stations[cols].copy()
        table["station"] = table["station"].astype(str)
        local = table["time"].dt.tz_convert(spec.timezone)
        table["doy"] = local.dt.day_of_year.astype("int16")
        table["date"] = local.dt.date
        self.table = table
        city = table.groupby("time", observed=True)[TARGET].median()
        self.city = pd.DataFrame(
            {
                "time": city.index,
                TARGET: city.to_numpy(),
                "doy": pd.DatetimeIndex(city.index).day_of_year,
            }
        )
        self.years = f"{local.min().year}-{local.max().year}"
        self.period = (local.min().date(), local.max().date())

    @classmethod
    def from_data_dir(
        cls, data_dir: Path, spec: DataSpec
    ) -> HistoricalContext | None:
        path = data_dir / spec.interim.stations_file
        if not path.exists():
            log.warning("%s missing; historical context disabled", path)
            return None
        return cls(read_interim(data_dir, spec), spec)

    def _window_values(
        self, date: dt.date, station: str | None, window_days: int
    ) -> np.ndarray:
        doy = date.timetuple().tm_yday
        if station is None:
            source = self.city
        else:
            if station not in self.spec.stations:
                raise KeyError(f"unknown station {station!r}")
            source = self.table[self.table["station"] == station]
        delta = (source["doy"].to_numpy(dtype="int64") - doy) % 365
        delta = np.minimum(delta, 365 - delta)
        values = source[TARGET].to_numpy(dtype="float64")[delta <= window_days]
        out: np.ndarray = values[~np.isnan(values)]
        return out

    def window_percentiles(
        self,
        date: dt.date,
        *,
        station: str | None = None,
        window_days: int = 7,
    ) -> dict[str, Any]:
        """Distribution of hourly values in the calendar window over all
        years of the record."""
        values = self._window_values(date, station, window_days)
        if len(values) == 0:
            return {"n_hours": 0}
        pct = np.percentile(values, PERCENTILES)
        return {
            "scope": station or "city median of the 12 stations",
            "pollutant": TARGET,
            "years": self.years,
            "window": f"{date.strftime('%d %b')} +/- {window_days} days",
            "n_hours": len(values),
            "mean": round(float(values.mean()), 1),
            **{
                f"p{p}": round(float(v), 1)
                for p, v in zip(PERCENTILES, pct, strict=True)
            },
        }

    def percentile_of(
        self,
        value: float,
        date: dt.date,
        *,
        station: str | None = None,
        window_days: int = 7,
    ) -> float | None:
        """Share of the window's hourly values at or below ``value``
        (0-100)."""
        values = self._window_values(date, station, window_days)
        if len(values) == 0 or value is None or np.isnan(value):
            return None
        return round(float((values <= value).mean() * 100.0), 1)

    def day_summary(
        self, date: dt.date, *, station: str | None = None
    ) -> dict[str, Any] | None:
        """Daily summary of one date of the record (None outside
        2013-03-01 .. 2017-02-28)."""
        if not (self.period[0] <= date <= self.period[1]):
            return None
        rows = self.table[self.table["date"] == date]
        if station is not None:
            if station not in self.spec.stations:
                raise KeyError(f"unknown station {station!r}")
            rows = rows[rows["station"] == station]
        if rows.empty:
            return None
        out: dict[str, Any] = {
            "date": date.isoformat(),
            "years_available": self.years,
        }
        per_station = []
        for name, group in rows.groupby("station", observed=True):
            per_station.append(self._station_day(str(name), group))
        out["stations"] = per_station
        if station is None:
            city_mean = float(
                np.nanmean(rows[TARGET].to_numpy(dtype="float64"))
            )
            daily_aqi = [
                s["daily_aqi"]
                for s in per_station
                if s["daily_aqi"] is not None
            ]
            out["city"] = {
                f"{TARGET}_daily_mean": round(city_mean, 1),
                "max_station_daily_aqi": max(daily_aqi) if daily_aqi else None,
                "hours_heavily_polluted_or_worse": int(
                    (rows[TARGET] > HEAVY_PM25).sum()
                ),
            }
        return out

    def _station_day(self, name: str, group: pd.DataFrame) -> dict[str, Any]:
        means = {
            p: float(np.nanmean(group[p].to_numpy(dtype="float64")))
            for p in self.spec.pollutants
        }
        o3 = (
            group.sort_values("time")["O3"]
            .rolling(8, min_periods=6)
            .mean()
            .max()
        )
        daily_inputs = {
            p: [means[p]] for p in self.spec.pollutants if p != "O3"
        }
        daily_inputs["O3"] = [float(o3) if not np.isnan(o3) else np.nan]
        values, iaqi_table = aqi(daily_inputs, averaging="daily")
        daily_aqi = None if np.isnan(values[0]) else int(values[0])
        cat = category(values)
        target = group[TARGET].to_numpy(dtype="float64")
        return {
            "station": name,
            f"{TARGET}_daily_mean": round(means[TARGET], 1),
            f"{TARGET}_hourly_max": None
            if np.all(np.isnan(target))
            else round(float(np.nanmax(target)), 1),
            "daily_aqi": daily_aqi,
            "category": f"{cat['zh'][0]} ({cat['en'][0]})"
            if daily_aqi is not None
            else None,
            "primary_pollutant": primary_pollutants(iaqi_table).iloc[0]
            or None,
            "n_hours_observed": int((~np.isnan(target)).sum()),
        }
