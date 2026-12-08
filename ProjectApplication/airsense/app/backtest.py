"""Test year: forecasts of March 2017 - February 2018 against readings.

The stacked models were trained on March 2013 - February 2016 and
tested on the half-year up to February 2017, all inside the UCI file.
Here they forecast the year after it, which they never saw, and are
scored against what the stations measured. As in the notebook's test,
the weather at the target hour is the weather later observed: ERA5 at
each station's grid point, mapped onto the station instruments as live
mode maps its weather forecast. The pollutant inputs are the readings
of the BJMEMC archive, the first 3 h of a gap holding the last reading. Scores use genuine
readings only and set the model against persistence, the value at the
issue time held.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from airsense.app.bias import StationMap
from airsense.app.export import export_days
from airsense.app.forecast import CITY_VARIABLES, station_inputs
from airsense.app.schemas import POLLUTANT_KEYS, Meta
from airsense.config import DataSpec, Settings
from airsense.data.bjmemc import SOURCE, download_days, load_readings
from airsense.data.era5 import (
    fetch_all_stations,
    fetch_archive,
    save_archive,
    station_coordinates,
)
from airsense.features.aqi import aqi, category, primary_pollutants
from airsense.features.wind import DEFAULT_CALM_THRESHOLD_MS
from airsense.stack.archive import (
    DEFAULT_LEADS,
    VERSION_COLUMN,
    forecast_for_keys,
    write_archive,
)
from airsense.stack.bundle import StackForecaster, StackLock
from airsense.stack.contract import (
    ERA5_POINT,
    HORIZONS,
    POLLUTANTS,
    STATIONS,
    TIMEZONE,
    forecast_keys,
    issue_features,
    target_features,
)

log = logging.getLogger(__name__)

Scores = dict[str, dict[str, dict[str, float]]]
"""Pollutant -> lead time (h) -> mae, persistence_mae and n."""

START = "2017-03-01 00:00"
END = "2018-02-28 23:00"
LEAD_IN = pd.Timedelta(days=28)
"""Data fetched before the start.

The lags and rain averages need two days; February 2017 also overlaps
the UCI file, which checks the archive against it.
"""
FILL_LIMIT_H = 3  
CITY = "city"
ATTRIBUTIONS = [
    f"Air quality: {SOURCE}",
    "Weather: ERA5 (Copernicus/ECMWF) via Open-Meteo, CC BY 4.0",
    "Boundary: OpenStreetMap contributors, ODbL",
]
NOTES = [
    "Test year: what the stacked model forecast for each hour of "
    "March 2017 to February 2018, the year after the data it was trained "
    "and tested on.",
    "Inputs: the stations' readings (BJMEMC, the source of the UCI file; "
    "the first 3 h of a gap hold the last reading) and, for the target "
    "hour, the weather later observed (ERA5 mapped onto the station "
    "instruments).",
    "Scores: mean absolute error against the measured values, beside "
    "persistence (the value at the issue time held).",
    "Temperature and wind on the map are ERA5, not station measurements.",
]


def fetch_inputs(
    settings: Settings, start: str = START, end: str = END
) -> list[str]:
    """Fetch the readings and ERA5 tables that are not on disk yet.

    Returns the day files the archive does not have.
    """
    first = (pd.Timestamp(start) - LEAD_IN).date()
    last = pd.Timestamp(end).date()
    _, missing = download_days(first, last, settings.bjmemc_dir)
    out = settings.test_era5_dir
    fetch_all_stations(
        station_coordinates(settings.external_dir),
        out,
        first.isoformat(),
        last.isoformat(),
    )
    if not (out / f"{CITY}.parquet").exists():
        table, meta = fetch_archive(
            *ERA5_POINT, first.isoformat(), last.isoformat()
        )
        save_archive(table, meta, out, CITY)
    return missing


def carried_forward(readings: pd.DataFrame) -> pd.DataFrame:
    """The pollutant inputs: the first 3 h of a gap hold the last
    reading.

    ``readings`` has one row per station and hour.
    """
    table = readings.sort_values(
        ["station", "time"], kind="mergesort"
    ).reset_index(drop=True)
    held = table.groupby("station", sort=False)[list(POLLUTANTS)].ffill(
        limit=FILL_LIMIT_H
    )
    table[list(POLLUTANTS)] = held
    return table


def target_table(era5_dir: Path, station_map: StationMap) -> pd.DataFrame:
    """Target-hour inputs: the station weather from ERA5 mapped onto
    the instruments, and the four city-wide ERA5 variables."""
    weather = pd.concat(
        [
            pd.read_parquet(era5_dir / f"{station}.parquet").assign(
                station=station
            )
            for station in STATIONS
        ],
        ignore_index=True,
    )
    table = station_inputs(station_map.apply(weather))
    city = pd.read_parquet(era5_dir / f"{CITY}.parquet")
    city = city[["time", *CITY_VARIABLES]].rename(columns=CITY_VARIABLES)
    return table.merge(city, on="time", how="left", validate="many_to_one")


def forecast_year(
    stack: StackForecaster,
    inputs: pd.DataFrame,
    target: pd.DataFrame,
    start: str = START,
    end: str = END,
    *,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Forecasts for every station and hour from ``start`` to ``end``
    at each lead time from 1 to 24 h.

    ``time`` is the target hour; rows the models cannot serve are NaN.
    """
    issue = issue_features(inputs[["time", "station", *POLLUTANTS]])
    target_inputs = target_features(target)
    hours = pd.date_range(start, end, freq="h", tz=TIMEZONE)
    frames = []
    for lead in HORIZONS:
        keys = forecast_keys(
            STATIONS, hours - pd.Timedelta(hours=lead), [lead]
        )
        frames.append(
            forecast_for_keys(
                stack, issue, target_inputs, keys, complete_target=True
            )
        )
        if progress:
            progress(f"lead {lead:>2} h: done")
    out = pd.concat(frames, ignore_index=True)
    out[list(POLLUTANTS)] = out[list(POLLUTANTS)].astype("float32")
    out[VERSION_COLUMN] = stack.version
    return out


def scored_rows(
    forecasts: pd.DataFrame, readings: pd.DataFrame, inputs: pd.DataFrame
) -> pd.DataFrame:
    """Each forecast (``pred_*``) beside the reading at the target hour
    (``true_*``) and the input at the issue time (``held_*``)."""
    table = forecasts.rename(columns={p: f"pred_{p}" for p in POLLUTANTS})
    truth = readings.rename(columns={p: f"true_{p}" for p in POLLUTANTS})
    table = table.merge(
        truth, on=["time", "station"], how="left", validate="many_to_one"
    )
    lead = pd.to_timedelta(table["horizon"].astype("int64"), unit="h")
    held = inputs.rename(
        columns={"time": "issue_time"} | {p: f"held_{p}" for p in POLLUTANTS}
    )
    return table.assign(issue_time=table["time"] - lead).merge(
        held, on=["issue_time", "station"], how="left", validate="many_to_one"
    )


def year_scores(table: pd.DataFrame) -> Scores:
    """MAE of the model and of persistence per pollutant and lead time.

    Both on the same rows: a reading at the target hour, a forecast and
    an input at the issue time.
    """
    lead = table["horizon"].to_numpy()
    out: Scores = {}
    for pollutant in POLLUTANTS:
        pred, true, held = (
            table[f"{kind}_{pollutant}"].to_numpy(dtype="float64")
            for kind in ("pred", "true", "held")
        )
        usable = ~(np.isnan(pred) | np.isnan(true) | np.isnan(held))
        rows: dict[str, dict[str, float]] = {}
        for hours in HORIZONS:
            sel = usable & (lead == hours)
            if sel.any():
                model = np.abs(pred[sel] - true[sel]).mean()
                persistence = np.abs(held[sel] - true[sel]).mean()
                rows[str(hours)] = {
                    "mae": round(float(model), 2),
                    "persistence_mae": round(float(persistence), 2),
                    "n": int(sel.sum()),
                }
        out[pollutant] = rows
    return out


def day_table(
    readings: pd.DataFrame, target: pd.DataFrame, forecasts: pd.DataFrame
) -> pd.DataFrame:
    """One row per station and test hour for the day files.

    The measured values and their AQI, ERA5 temperature and wind, and
    the forecasts of the two layers' lead times.
    """
    table = readings.reset_index(drop=True)
    values, iaqi = aqi({p: table[p].to_numpy() for p in POLLUTANTS})
    table["aqi"] = values
    table["cat"] = category(values)["level"].to_numpy()
    table["primary"] = primary_pollutants(iaqi).to_numpy()
    weather = target[["time", "station", "TEMP", "U", "V", "WSPM"]].rename(
        columns={"TEMP": "temp", "U": "u", "V": "v"}
    )
    table = table.merge(
        weather, on=["time", "station"], how="left", validate="one_to_one"
    )
    table["calm"] = table["WSPM"] < DEFAULT_CALM_THRESHOLD_MS
    table["imputed"] = False
    for layer, lead in zip(("a", "b"), DEFAULT_LEADS, strict=True):
        part = forecasts.loc[
            forecasts["horizon"] == lead, ["time", "station", *POLLUTANTS]
        ].rename(columns={p: f"fc_{layer}_{p}" for p in POLLUTANTS})
        table = table.merge(
            part, on=["time", "station"], how="left", validate="one_to_one"
        )
        table[f"est_{layer}"] = table[f"fc_{layer}_PM2.5"]
    return table


def write_meta(
    out_dir: Path,
    scores: Scores,
    *,
    version: str,
    start: str = START,
    end: str = END,
) -> Path:
    leads = dict(zip(("est_a", "est_b"), DEFAULT_LEADS, strict=True))
    pm25 = scores.get("PM2.5", {})
    meta = Meta(
        generated_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        period_start=start,
        period_end=end,
        model_runs={k: f"{version}, {h} h ahead" for k, h in leads.items()},
        model_metrics={
            k: {"mae": pm25[str(h)]["mae"]}
            for k, h in leads.items()
            if str(h) in pm25
        },
        model_leads=leads,
        attributions=ATTRIBUTIONS,
        notes=NOTES,
        scores={POLLUTANT_KEYS[p]: rows for p, rows in scores.items()},
    )
    path = out_dir / "meta.json"
    path.write_text(meta.model_dump_json(indent=1), encoding="utf-8")
    return path


def _forecasts(
    settings: Settings,
    lock: StackLock,
    inputs: pd.DataFrame,
    target: pd.DataFrame,
    *,
    force: bool,
    progress: Callable[[str], None] | None,
) -> pd.DataFrame:
    """The year's forecasts, from disk if this model made them."""
    path = settings.test_forecasts_path
    if path.exists() and not force:
        table = pd.read_parquet(path)
        if (table[VERSION_COLUMN] == lock.version).all():
            return table
        log.info("%s holds another model's forecasts", path)
    stack = StackForecaster.load(settings.stack_path, lock)
    table = forecast_year(stack, inputs, target, progress=progress)
    write_archive(table, path)
    return table


def run(
    settings: Settings,
    spec: DataSpec,
    *,
    out_dir: Path | None = None,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fetch, forecast, score and write ``data/test`` of the explorer.

    Returns the scores, the folder and the number of day files.
    """
    missing = fetch_inputs(settings)
    first = (pd.Timestamp(START) - LEAD_IN).strftime("%Y-%m-%d %H:%M")
    readings = load_readings(settings.bjmemc_dir, first, END, spec.ranges)
    inputs = carried_forward(readings)
    target = target_table(
        settings.test_era5_dir, StationMap.load(settings.station_map_path)
    )
    lock = StackLock.read(settings.stack_lock_path)
    forecasts = _forecasts(
        settings, lock, inputs, target, force=force, progress=progress
    )
    scores = year_scores(scored_rows(forecasts, readings, inputs))
    out = out_dir or settings.data_dir.parent / "web/public/data/test"
    shown = readings[readings["time"] >= pd.Timestamp(START, tz=TIMEZONE)]
    table = day_table(shown, target, forecasts)
    files = export_days(table, spec, out)
    write_meta(out, scores, version=lock.version)
    return {
        "scores": scores,
        "out_dir": out,
        "days": len(files),
        "missing_files": missing,
    }
