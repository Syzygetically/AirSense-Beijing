"""Hourly station readings after the UCI file, from the BJMEMC archive.

The UCI file ends on 28 February 2017. Later hours come from the
Beijing Municipal Environmental Monitoring Center (BJMEMC), the source
of the UCI data, as archived by quotsoft.net/air: per day, one
``beijing_all`` file (PM2.5, PM10) and one ``beijing_extra`` file
(SO2, NO2, O3, CO), each with a column per station.
"""

from __future__ import annotations

import datetime as dt
import logging
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE_URL = "https://quotsoft.net/air/data"
KINDS: tuple[str, ...] = ("all", "extra")
TIMEZONE = "Asia/Shanghai"
POLLUTANTS: tuple[str, ...] = ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")
STATIONS_ZH: dict[str, str] = {
    "奥体中心": "Aotizhongxin",
    "昌平": "Changping",
    "定陵": "Dingling",
    "东四": "Dongsi",
    "官园": "Guanyuan",
    "古城": "Gucheng",
    "怀柔": "Huairou",
    "农展馆": "Nongzhanguan",
    "顺义": "Shunyi",
    "天坛": "Tiantan",
    "万柳": "Wanliu",
    "万寿西宫": "Wanshouxigong",
}
"""BJMEMC columns of the 12 UCI stations.

The district stations carry the district's name: 昌平 is the UCI
file's 昌平镇, 怀柔 its 怀柔镇 and 顺义 its 顺义新城.
"""
CO_MG_TO_UG = 1000.0  # BJMEMC gives CO in mg/m3, the UCI file in ug/m3
HEADER = "date,hour,type"
SOURCE = (
    "Beijing Municipal Environmental Monitoring Center, "
    "archived by quotsoft.net/air"
)


def file_name(kind: str, day: dt.date) -> str:
    return f"beijing_{kind}_{day:%Y%m%d}.csv"


def download_days(
    start: dt.date,
    end: dt.date,
    out_dir: Path,
    *,
    pause_s: float = 0.2,
    timeout: int = 30,
) -> tuple[int, list[str]]:
    """Save the day files of ``start`` to ``end`` (inclusive).

    Files already present are kept. Returns the number of files
    fetched and the names the archive does not have (it answers those
    with a "Not Found" page).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched, missing = 0, []
    with requests.Session() as session:
        for day in pd.date_range(start, end, freq="D").date:
            for kind in KINDS:
                name = file_name(kind, day)
                target = out_dir / name
                if target.exists():
                    continue
                response = session.get(f"{BASE_URL}/{name}", timeout=timeout)
                _time.sleep(pause_s)
                if response.status_code == 404:
                    missing.append(name)
                    continue
                response.raise_for_status()
                text = response.content.decode("utf-8-sig")
                if not text.startswith(HEADER):
                    missing.append(name)
                    continue
                partial = target.with_suffix(".part")
                partial.write_text(text, encoding="utf-8")
                partial.replace(target)
                fetched += 1
    if missing:
        log.warning("the archive has no %s", ", ".join(missing))
    return fetched, missing


def read_day(path: Path) -> pd.DataFrame:
    """Long table (time, station, pollutant, value) of one day file.

    Hour ``h`` of a day is the hour ending at ``h``:00, as in the UCI
    file. CO is converted to ug/m3.
    """
    raw = pd.read_csv(path, encoding="utf-8", dtype={"date": str})
    rows = raw[raw["type"].isin(POLLUTANTS)]
    present = [name for name in STATIONS_ZH if name in rows.columns]
    long = rows.melt(
        id_vars=["date", "hour", "type"],
        value_vars=present,
        var_name="station",
        value_name="value",
    )
    day = pd.to_datetime(long["date"], format="%Y%m%d")
    hours = pd.to_timedelta(long["hour"].astype("int64"), unit="h")
    value = pd.to_numeric(long["value"], errors="coerce")
    value = value.where(long["type"] != "CO", value * CO_MG_TO_UG)
    return pd.DataFrame(
        {
            "time": (day + hours).dt.tz_localize(TIMEZONE),
            "station": long["station"].map(STATIONS_ZH),
            "pollutant": long["type"],
            "value": value.astype("float64"),
        }
    )


def load_readings(
    raw_dir: Path,
    start: str,
    end: str,
    ranges: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Wide table (time, station, six pollutants) for the 12 stations.

    One row per station and hour from ``start`` to ``end`` (local,
    inclusive); a reading that is absent or outside ``ranges`` is NaN.
    """
    index = pd.date_range(start, end, freq="h", tz=TIMEZONE)
    days = pd.date_range(index[0].date(), index[-1].date(), freq="D").date
    frames = [
        read_day(path)
        for day in days
        for kind in KINDS
        if (path := raw_dir / file_name(kind, day)).exists()
    ]
    if not frames:
        raise FileNotFoundError(f"no BJMEMC day files in {raw_dir}")
    long = pd.concat(frames, ignore_index=True)
    wide = long.pivot_table(
        index=["station", "time"],
        columns="pollutant",
        values="value",
        aggfunc="mean",
    )
    stations = sorted(STATIONS_ZH.values())
    full = pd.MultiIndex.from_product(
        [stations, index], names=["station", "time"]
    )
    wide = wide.reindex(full).reindex(columns=list(POLLUTANTS))
    for pollutant in POLLUTANTS:
        lo, hi = ranges.get(pollutant, (0.0, np.inf))
        column = wide[pollutant]
        wide[pollutant] = column.where(column.between(lo, hi))
    table = wide.reset_index()[["time", "station", *POLLUTANTS]]
    table.columns.name = None
    return table
