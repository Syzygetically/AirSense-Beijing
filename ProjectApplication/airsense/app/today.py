"""Records served by ``/now`` and ``/forecast``, shaped like day files.

In a ``/now`` record the measured slots carry the stations' latest
readings (with ``measured_at``), or the CAMS field when the snapshot has
none; then the two model layers carry what the stacked models give for
this hour when started from the values of 3 h and 24 h ago. Live mode
(``web/src/live.ts``) needs ``/forecast`` to answer for the same
``now`` as ``/now`` and ``model`` to carry the PM2.5 test errors of
every lead time from 1 h to 24 h.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from airsense.app.forecast import CARD_LEADS, LiveForecast, LiveForecaster
from airsense.app.live import Snapshot
from airsense.app.schemas import POLLUTANT_KEYS, SCHEMA_VERSION
from airsense.config import DataSpec
from airsense.features.aqi import aqi, category, primary_pollutants
from airsense.features.wind import (
    DEFAULT_CALM_THRESHOLD_MS,
    direction_speed_to_uv,
)
from airsense.stack.contract import HORIZONS, MAX_HORIZON

MODEL_LAYERS: tuple[str, str] = ("est_a", "est_b")


def _num(value: Any, decimals: int = 2) -> float | None:
    if value is None:
        return None
    f = float(value)
    return None if math.isnan(f) else round(f, decimals)


def air_quality_entries(
    rows: pd.DataFrame, spec: DataSpec
) -> list[dict[str, Any]]:
    """Pollutant values, hourly AQI (HJ 633-2026), category and primary
    pollutant per row."""
    values, iaqi_table = aqi(
        {p: rows[p].to_numpy(dtype="float64") for p in spec.pollutants}
    )
    cats = category(values)
    primary = primary_pollutants(iaqi_table)
    out: list[dict[str, Any]] = []
    for i, (_, row) in enumerate(rows.iterrows()):
        entry: dict[str, Any] = {
            POLLUTANT_KEYS[p]: _num(row[p]) for p in spec.pollutants
        }
        entry["aqi"] = None if np.isnan(values[i]) else int(values[i])
        entry["cat"] = int(cats["level"][i]) or None
        entry["cat_zh"] = cats["zh"][i] or None
        entry["cat_en"] = cats["en"][i] or None
        entry["primary"] = primary.iloc[i] or None
        out.append(entry)
    return out


def air_quality_summary(
    rows: pd.DataFrame, spec: DataSpec
) -> dict[str, dict[str, Any]]:
    """``air_quality_entries`` keyed by station (one row each)."""
    entries = air_quality_entries(rows, spec)
    return {
        str(station): entry
        for station, entry in zip(rows["station"], entries, strict=True)
    }


def wind_summary(weather_rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Wind components from the (corrected) 10 m forecast wind: u east,
    v north, speed, calm."""
    u, v = direction_speed_to_uv(
        weather_rows["wind_direction_10m"], weather_rows["wind_speed_10m"]
    )
    out: dict[str, dict[str, Any]] = {}
    for i, (_, row) in enumerate(weather_rows.iterrows()):
        speed = _num(row["wind_speed_10m"])
        out[str(row["station"])] = {
            "u": _num(u.iloc[i]),
            "v": _num(v.iloc[i]),
            "wspm": speed,
            "wd_deg": _num(row["wind_direction_10m"], 0),
            "calm": None
            if speed is None
            else bool(speed < DEFAULT_CALM_THRESHOLD_MS),
            "temp": _num(row["temperature_2m"], 1),
            "blh": _num(row["boundary_layer_height"], 0),
        }
    return out


def model_block(
    forecaster: LiveForecaster | None, live: LiveForecast | None
) -> dict[str, Any]:
    """Model version, leads, inputs and PM2.5 test errors at 1-24 h."""
    if forecaster is None:
        return {"available": False}
    card = forecaster.card()
    return {
        "available": True,
        "version": forecaster.version,
        "leads_h": dict(zip(MODEL_LAYERS, forecaster.leads, strict=True)),
        "max_lead_h": MAX_HORIZON,
        "inputs": dict(live.notes) if live is not None else {},
        "test_mae_pm25_ugm3": card.mae_by_lead("PM2.5", HORIZONS),
        "test_persistence_mae_pm25_ugm3": {
            str(lead): card.persistence_mae("PM2.5", lead) for lead in HORIZONS
        },
    }


def now_record(
    snapshot: Snapshot, forecaster: LiveForecaster | None, spec: DataSpec
) -> dict[str, Any]:
    """One hour record for ``now``: the stations' readings (else CAMS),
    AQI, wind and the forecasts valid at this hour."""
    now = snapshot.now
    stations = air_quality_summary(snapshot.current_rows(), spec)
    if snapshot.measured is not None:
        read = snapshot.measured.set_index("station")["time"]
        for name, entry in stations.items():
            when = read.get(name)
            entry["measured_at"] = None if when is None else when.isoformat()
    weather = (
        forecaster.corrected_weather(snapshot.weather)
        if forecaster
        else snapshot.weather
    )
    wind = wind_summary(weather[weather["time"] == now])
    live = forecaster.forecast(snapshot) if forecaster is not None else None
    layers: dict[str, dict[str, float]] = (
        {
            key: live.at_now(lead)
            for key, lead in zip(MODEL_LAYERS, forecaster.leads, strict=True)
        }
        if forecaster and live
        else {}
    )
    for name, entry in stations.items():
        entry.update(wind.get(name, {}))
        for key in MODEL_LAYERS:
            entry[key] = _num(layers.get(key, {}).get(name))
        entry["imputed"] = False
    return {
        "schema_version": SCHEMA_VERSION,
        "t": now.isoformat(),
        "stations": stations,
        "provenance": snapshot.provenance,
        "model_run": forecaster.version if forecaster else None,
        "model": model_block(forecaster, live),
    }


def forecast_records(
    snapshot: Snapshot,
    forecaster: LiveForecaster | None,
    spec: DataSpec,
    *,
    hours: int = 24,
) -> dict[str, Any]:
    """Hourly records after ``now``. Each station carries the stacked
    forecast of the six pollutants with its AQI (first 24 h only: the
    models' longest lead time), the CAMS PM2.5 forecast for comparison
    and the forecast wind."""
    hours = max(1, min(int(hours), 72))
    now = snapshot.now
    horizon = now + pd.Timedelta(hours=hours)
    weather = (
        forecaster.corrected_weather(snapshot.weather)
        if forecaster
        else snapshot.weather
    )
    live = forecaster.forecast(snapshot) if forecaster is not None else None
    by_time: dict[pd.Timestamp, dict[str, dict[str, Any]]] = {}
    if live is not None:
        issued = live.until(hours).reset_index(drop=True)
        entries = air_quality_entries(issued, spec)
        has_value = (
            issued[list(spec.pollutants)].notna().any(axis=1).to_numpy()
        )
        for i, entry in enumerate(entries):
            if has_value[i]:
                slot = by_time.setdefault(
                    pd.Timestamp(issued["time"].iloc[i]), {}
                )
                slot[str(issued["station"].iloc[i])] = entry
    records = []
    times = sorted(
        t for t in snapshot.weather["time"].unique() if now < t <= horizon
    )
    aq = snapshot.air_quality
    for t in times:
        ts = pd.Timestamp(t)
        per_station: dict[str, Any] = {}
        wind = wind_summary(weather[weather["time"] == ts])
        cams = aq[aq["time"] == ts].set_index(
            aq[aq["time"] == ts]["station"].astype(str)
        )
        forecasts = by_time.get(ts, {})
        for name in spec.stations:
            item: dict[str, Any] = dict(wind.get(name, {}))
            item["forecast"] = forecasts.get(name)
            item["pm25_cams"] = (
                _num(cams.loc[name, "PM2.5"]) if name in cams.index else None
            )
            per_station[name] = item
        lead = int((ts - now) / pd.Timedelta(hours=1))
        records.append(
            {"t": ts.isoformat(), "lead_h": lead, "stations": per_station}
        )
    card = forecaster.card() if forecaster else None
    start = (
        "the stations' latest measurements, held over the 24 h before,"
        if snapshot.measured is not None
        else "the CAMS field (about 45 km)"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "now": now.isoformat(),
        "hours": records,
        "uncertainty": {
            "test_mae_pm25_ugm3_by_lead_h": card.mae_by_lead(
                "PM2.5", CARD_LEADS
            )
            if card
            else None,
            "note": "test errors were measured with station measurements as "
            "the starting point and the weather later observed; a live "
            f"forecast starts from {start} and a GFS weather forecast, so "
            "expect larger errors",
        },
        "provenance": snapshot.provenance,
        "model_run": forecaster.version if forecaster else None,
        "model": model_block(forecaster, live),
    }
