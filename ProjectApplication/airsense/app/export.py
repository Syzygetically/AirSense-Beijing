"""Write the web explorer's day files, stations.json and meta.json."""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from airsense.app.schemas import (
    POLLUTANT_KEYS,
    SCHEMA_VERSION,
    DayFile,
    HourRecord,
    Meta,
    StationHour,
    StationInfo,
)
from airsense.config import DataSpec, get_settings, load_data_spec
from airsense.data.era5 import station_coordinates
from airsense.data.impute import impute_features
from airsense.data.load import read_interim
from airsense.features.aqi import aqi, category, primary_pollutants
from airsense.features.wind import direction_speed_to_uv
from airsense.stack.archive import (
    DEFAULT_LEADS,
    estimates_for_export,
    load_archive,
)
from airsense.stack.bundle import StackLock
from airsense.stack.dataset import SPLIT_STARTS

log = logging.getLogger(__name__)

TARGET = "PM2.5"

ATTRIBUTIONS = [
    "Air-quality and station weather: UCI Beijing Multi-Site Air-Quality "
    "Data (Zhang et al. 2017), CC BY 4.0",
    "Weather reanalysis: ERA5 (Copernicus/ECMWF) via Open-Meteo, CC BY 4.0",
    "Boundary: OpenStreetMap contributors, ODbL",
]


def _none_if_nan(value: Any, *, decimals: int = 2) -> float | None:
    """Rounded float or None for missing values ."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value), decimals)


def _is_filled(value: Any) -> bool:
    """True for a non-empty string; an empty CSV cell arrives as NaN and
    must not count."""
    return isinstance(value, str) and bool(value.strip())


def prepare_export_table(
    stations: pd.DataFrame,
    spec: DataSpec,
    *,
    estimates: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """One row per station-hour with AQI, category, wind components and
    optional model estimates."""
    imputed = impute_features(stations, spec)
    table = stations[["time", "station", *spec.pollutants, "WSPM"]].copy()
    values, iaqi_table = aqi({p: table[p].to_numpy() for p in spec.pollutants})
    table["aqi"] = values
    table["cat"] = category(values)["level"].to_numpy()
    table["primary"] = primary_pollutants(iaqi_table).to_numpy()
    u, v = direction_speed_to_uv(imputed["wd_deg"], imputed["WSPM"])
    table["u"], table["v"] = u.to_numpy(), v.to_numpy()
    table["calm"] = imputed["calm"].to_numpy().astype(bool)
    table["temp"] = imputed["TEMP"].to_numpy()
    flags = [c for c in imputed.columns if c.endswith("_missing")]
    table["imputed"] = imputed[flags].max(axis=1).to_numpy().astype(bool)
    table["_station_str"] = table["station"].astype(str)
    for key, preds in (estimates or {}).items():
        right = preds[["time", "station", "yhat"]].copy()
        right["_station_str"] = right["station"].astype(str)
        merged = table[["time", "_station_str"]].merge(
            right[["time", "_station_str", "yhat"]],
            on=["time", "_station_str"],
            how="left",
        )
        table[key] = merged["yhat"].to_numpy()
    table = table.drop(columns=["_station_str"])
    return table


def _forecast_set(
    row: pd.Series, layer: str, spec: DataSpec
) -> dict[str, float] | None:
    """The six pollutants of a test-year forecast layer, if any."""
    values = {
        POLLUTANT_KEYS[p]: _none_if_nan(row.get(f"{layer}_{p}"))
        for p in spec.pollutants
    }
    kept = {k: v for k, v in values.items() if v is not None}
    return kept or None


def _station_hour(row: pd.Series, spec: DataSpec) -> StationHour:
    payload: dict[str, Any] = {
        POLLUTANT_KEYS[p]: _none_if_nan(row[p]) for p in spec.pollutants
    }
    aqi_value = _none_if_nan(row["aqi"])
    payload.update(
        aqi=int(aqi_value) if aqi_value is not None else None,
        cat=int(row["cat"]) if row["cat"] else None,
        primary=row["primary"] or None,
        est_a=_none_if_nan(row.get("est_a")),
        est_b=_none_if_nan(row.get("est_b")),
        fc_a=_forecast_set(row, "fc_a", spec),
        fc_b=_forecast_set(row, "fc_b", spec),
        u=_none_if_nan(row["u"]),
        v=_none_if_nan(row["v"]),
        wspm=_none_if_nan(row["WSPM"]),
        calm=bool(row["calm"]),
        temp=_none_if_nan(row.get("temp"), decimals=1),
        imputed=bool(row["imputed"]),
    )
    return StationHour(**payload)


def export_days(
    table: pd.DataFrame,
    spec: DataSpec,
    out_dir: Path,
    *,
    dates: list[dt.date] | None = None,
) -> list[Path]:
    """Write ``days/YYYY-MM-DD.json`` for the given dates (default:
    every date in the table)."""
    days_dir = out_dir / "days"
    days_dir.mkdir(parents=True, exist_ok=True)
    local = table["time"].dt.tz_convert(spec.timezone)
    table = table.assign(
        _date=local.dt.date, _iso=local.dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    )
    wanted = set(dates) if dates else set(table["_date"].unique())
    written: list[Path] = []
    for date, day in table[table["_date"].isin(wanted)].groupby("_date"):
        hours: list[HourRecord] = []
        for iso, hour in day.groupby("_iso", sort=True):
            records = {
                str(r["station"]): _station_hour(r, spec)
                for _, r in hour.iterrows()
            }
            hours.append(HourRecord(t=str(iso), stations=records))
        payload = DayFile(date=str(date), hours=hours)
        path = days_dir / f"{date}.json"
        path.write_text(
            payload.model_dump_json(exclude_none=True), encoding="utf-8"
        )
        written.append(path)
    log.info("wrote %d day files to %s", len(written), days_dir)
    return written


def export_stations(coordinates: pd.DataFrame, out_dir: Path) -> Path:
    infos = [
        StationInfo(
            station=str(name),
            name_zh=str(row.get("name_zh", "")),
            lat=float(row["lat"]),
            lon=float(row["lon"]),
            source=str(row.get("source", "")),
            verified=_is_filled(row.get("verified_on")),
        )
        for name, row in coordinates.iterrows()
    ]
    path = out_dir / "stations.json"
    path.write_text(
        json.dumps(
            [i.model_dump() for i in infos], ensure_ascii=False, indent=1
        ),
        encoding="utf-8",
    )
    return path


def export_meta(
    out_dir: Path,
    spec: DataSpec,
    *,
    model_runs: dict[str, str],
    model_metrics: dict[str, dict[str, float]],
    notes: list[str],
    model_leads: dict[str, int],
    in_sample_before: str,
) -> Path:
    meta = Meta(
        generated_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        period_start=spec.period.start,
        period_end=spec.period.end,
        model_runs=model_runs,
        model_metrics=model_metrics,
        model_leads=model_leads,
        in_sample_before=in_sample_before,
        attributions=ATTRIBUTIONS,
        notes=notes,
    )
    path = out_dir / "meta.json"
    path.write_text(meta.model_dump_json(indent=1), encoding="utf-8")
    log.info("schema %s meta written to %s", SCHEMA_VERSION, path)
    return path


def export_explorer(
    start: str,
    end: str,
    *,
    out_dir: Path | None = None,
) -> tuple[Path, int]:
    """Write the day files of [start, end], stations.json and meta.json.

    The model layers ``est_a`` and ``est_b`` hold the stacked forecasts
    valid at each hour, issued ``DEFAULT_LEADS`` hours earlier (from
    ``airsense stack archive``). Returns the folder and the number of
    day files written.
    """
    settings, spec = get_settings(), load_data_spec()
    out_dir = out_dir or settings.data_dir.parent / "web" / "public" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = StackLock.read(settings.stack_lock_path)
    archive = load_archive(settings.stack_archive_path, version=lock.version)
    skill = lock.skill.get("pollutants", {}).get(TARGET, {})
    lead_a, lead_b = DEFAULT_LEADS
    estimates: dict[str, pd.DataFrame] = {}
    runs: dict[str, str] = {}
    metrics: dict[str, dict[str, float]] = {}
    for key, lead in zip(("est_a", "est_b"), DEFAULT_LEADS, strict=True):
        estimates[key] = estimates_for_export(archive, lead, TARGET)
        runs[key] = f"{lock.version}, {lead} h ahead"
        metrics[key] = {
            name: float(value)
            for name, value in skill.get(str(lead), {}).items()
            if isinstance(value, int | float)
        }
    mae_a, mae_b = (metrics[k].get("mae") for k in ("est_a", "est_b"))
    in_sample_note = (
        "Before 1 September 2016 the model saw these hours in training or "
        "validation, so its forecasts there look better than they would in "
        "use."
    )
    if mae_a is not None and mae_b is not None:
        in_sample_note += (
            " On the test half-year (September 2016 to February 2017) the "
            f"mean absolute error of {TARGET} is {mae_a:.0f} µg/m³ at "
            f"{lead_a} h and {mae_b:.0f} µg/m³ at {lead_b} h."
        )
    notes = [
        "Colours are smoothed from the 12 stations and drawn only inside the "
        "Beijing boundary; they are estimates everywhere, even at a station, "
        "whose marker shows its exact value.",
        "Forecast layers: what the stacked model "
        "(HistGradientBoosting, XGBoost and CatBoost blended by a ridge) "
        f"forecast for each hour {lead_a} h and {lead_b} h earlier, given the "
        "weather later observed at that hour. A live forecast uses a weather "
        "forecast instead and is less accurate.",
        in_sample_note,
        "The model's inputs use the gap-filled pollutant series; the "
        "measured layer and its AQI show genuine sensor readings only.",
        "Station coordinates are unverified.",
    ]
    stations = read_interim(settings.data_dir, spec)
    table = prepare_export_table(stations, spec, estimates=estimates)
    dates = [d.date() for d in pd.date_range(start, end, freq="D")]
    files = export_days(table, spec, out_dir, dates=dates)
    export_stations(station_coordinates(settings.external_dir), out_dir)
    export_meta(
        out_dir,
        spec,
        model_runs=runs,
        model_metrics=metrics,
        notes=notes,
        model_leads={"est_a": lead_a, "est_b": lead_b},
        in_sample_before=SPLIT_STARTS["test"],
    )
    return out_dir, len(files)
