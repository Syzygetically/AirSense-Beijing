"""Live mode inputs: CAMS air quality and GFS weather from Open-Meteo,
and, with a WAQI token, the stations' own measurements.

The Open-Meteo endpoints are free and need no key. Without
measurements the CAMS field stands in for them.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import time as _time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import requests

from airsense.app import measured
from airsense.data.era5 import (
    DEFAULT_HOURLY,
    DEFAULT_TIMEZONE,
    fetch_json,
    payload_table,
)
from airsense.stack.contract import ERA5_POINT

log = logging.getLogger(__name__)

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AQ_VARIABLES: dict[str, str] = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "sulphur_dioxide": "SO2",
    "nitrogen_dioxide": "NO2",
    "carbon_monoxide": "CO",
    "ozone": "O3",
}
# the model the bias map was fitted against
DEFAULT_FORECAST_MODEL = "gfs_seamless"
RAIN_HISTORY_DAYS = 92
"""Days of hourly precipitation fetched for the rain averages.

The models read those averages as a clock since the last rain: they
only fall to zero after 36 and 72 dry days, so two days of history
would put a dry spell where the training data has almost none.
"""
RAIN_HISTORY_TTL_S = 6 * 3600.0
AIR_QUALITY_PROVENANCE = {
    "source": (
        "CAMS global atmospheric composition forecast via the Open-Meteo "
        "Air Quality API"
    ),
    "resolution": "model field, about 0.4 degrees (45 km), hourly",
    "licence": (
        "CC BY 4.0 (Copernicus Atmosphere Monitoring Service, Open-Meteo)"
    ),
    "url": AIR_QUALITY_URL,
}


class LiveUnavailable(RuntimeError):
    """No snapshot to serve: network down and nothing cached."""


def air_quality_params(lat: float, lon: float) -> dict[str, Any]:
    """Two past days: the forecast issued 24 h ago looks 24 h back."""
    return {
        "latitude": lat,
        "longitude": lon,
        "current": ",".join(AQ_VARIABLES),
        "hourly": ",".join(AQ_VARIABLES),
        "timezone": DEFAULT_TIMEZONE,
        "past_days": 2,
        "forecast_days": 3,
        "domains": "cams_global",
    }


def forecast_params(
    lat: float, lon: float, *, model: str = DEFAULT_FORECAST_MODEL
) -> dict[str, Any]:
    return {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(DEFAULT_HOURLY),
        "models": model,
        "timezone": DEFAULT_TIMEZONE,
        "wind_speed_unit": "ms",
        "past_days": 2,
        "forecast_days": 3,
    }


def rain_history_params(
    lat: float, lon: float, *, model: str = DEFAULT_FORECAST_MODEL
) -> dict[str, Any]:
    return {
        "latitude": lat,
        "longitude": lon,
        "hourly": "precipitation",
        "models": model,
        "timezone": DEFAULT_TIMEZONE,
        "past_days": RAIN_HISTORY_DAYS,
        "forecast_days": 1,
    }


@dataclass
class RawLive:
    """Payloads of one refresh, per station in ``stations`` order."""

    stations: list[str]
    air_quality: list[dict[str, Any]]
    forecast: list[dict[str, Any]]
    fetched_at: str
    forecast_model: str = DEFAULT_FORECAST_MODEL
    timezone: str = DEFAULT_TIMEZONE
    city_forecast: dict[str, Any] | None = None
    """Weather at the ERA5 grid point (absent in older captures)."""
    rain_history: list[dict[str, Any]] | None = None
    """``RAIN_HISTORY_DAYS`` of hourly rain per station, same order."""
    measurements: list[dict[str, Any]] | None = None
    """Latest WAQI reading per station, same order (needs a token)."""

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.__dict__, ensure_ascii=False)
        path.write_text(text, encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> RawLive:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def fetch_raw(
    coordinates: pd.DataFrame,
    *,
    rain_history: list[dict[str, Any]] | None = None,
    waqi_token: str | None = None,
) -> RawLive:
    """Fetch one refresh for ``coordinates`` (indexed by station name).

    Air quality and weather per station, the weather at the ERA5 grid
    point, the rain history unless ``rain_history`` is given, and the
    stations' measurements when ``waqi_token`` is set.
    """
    stations = [str(s) for s in coordinates.index]
    aq, fc = [], []
    rain = rain_history
    with requests.Session() as session:
        for _station, row in coordinates.iterrows():
            lat, lon = float(row["lat"]), float(row["lon"])
            aq.append(
                fetch_json(
                    AIR_QUALITY_URL,
                    air_quality_params(lat, lon),
                    session=session,
                )
            )
            fc.append(
                fetch_json(
                    FORECAST_URL,
                    forecast_params(lat, lon),
                    session=session,
                )
            )
        city = fetch_json(
            FORECAST_URL,
            forecast_params(*ERA5_POINT),
            session=session,
        )
        if rain is None:
            rain = [
                fetch_json(
                    FORECAST_URL,
                    rain_history_params(float(row["lat"]), float(row["lon"])),
                    session=session,
                )
                for _station, row in coordinates.iterrows()
            ]
    # after Open-Meteo: without it there is no snapshot to add them to
    readings = None
    if waqi_token:
        try:
            readings = measured.fetch_measurements(waqi_token, stations)
        except Exception as exc:
            # the error text can hold the token: name the error only
            log.warning(
                "station measurements unavailable (%s); the CAMS field "
                "stands in for them",
                type(exc).__name__,
            )
    return RawLive(
        stations=stations,
        air_quality=aq,
        forecast=fc,
        fetched_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        city_forecast=city,
        rain_history=rain,
        measurements=readings,
    )


def _hourly_table(
    payloads: list[dict[str, Any]],
    stations: list[str],
    timezone: str,
    rename: dict[str, str],
) -> pd.DataFrame:
    frames = []
    for station, payload in zip(stations, payloads, strict=True):
        table = payload_table(payload, timezone).rename(columns=rename)
        table.insert(1, "station", station)
        frames.append(table)
    out = pd.concat(frames, ignore_index=True)
    out["station"] = pd.Categorical(out["station"], categories=stations)
    return out.sort_values(["station", "time"], kind="mergesort").reset_index(
        drop=True
    )


def air_quality_table(raw: RawLive) -> pd.DataFrame:
    """Long table (time, station, the six pollutants), all in ug/m3."""
    return _hourly_table(
        raw.air_quality, raw.stations, raw.timezone, AQ_VARIABLES
    )


def forecast_table(raw: RawLive) -> pd.DataFrame:
    """Long table (time, station, 13 ERA5 variables), uncorrected."""
    return _hourly_table(raw.forecast, raw.stations, raw.timezone, {})


def city_table(raw: RawLive) -> pd.DataFrame | None:
    """Hourly weather at the ERA5 grid point, uncorrected."""
    if raw.city_forecast is None:
        return None
    table = payload_table(raw.city_forecast, raw.timezone)
    return table.sort_values("time", kind="mergesort").reset_index(drop=True)


def rain_table(raw: RawLive) -> pd.DataFrame | None:
    """Rain history (time, station, precipitation in mm/h), if any."""
    if raw.rain_history is None:
        return None
    return _hourly_table(raw.rain_history, raw.stations, raw.timezone, {})


def current_time(raw: RawLive) -> pd.Timestamp:
    """The latest "now" hour reported by the air-quality endpoint."""
    times = [
        pd.Timestamp(p["current"]["time"])
        for p in raw.air_quality
        if "current" in p
    ]
    if not times:
        raise ValueError("payloads carry no 'current' block")
    return max(times).tz_localize(raw.timezone)


@dataclass
class Snapshot:
    raw: RawLive
    air_quality: pd.DataFrame
    weather: pd.DataFrame
    now: pd.Timestamp
    fetched_at: dt.datetime
    provenance: dict[str, Any] = field(default_factory=dict)
    city_weather: pd.DataFrame | None = None
    rain_history: pd.DataFrame | None = None
    measured: pd.DataFrame | None = None
    """Recent station readings (``measured.measurement_table``)."""

    def age_seconds(self, at: dt.datetime | None = None) -> float:
        return (
            (at or dt.datetime.now(dt.UTC)) - self.fetched_at
        ).total_seconds()

    def current_rows(self) -> pd.DataFrame:
        """One air-quality row per station at ``now`` (latest hour).

        The stations' readings when the snapshot has them, empty for a
        station without a recent one; else the CAMS field.
        """
        rows: pd.DataFrame = self.air_quality[
            self.air_quality["time"] == self.now
        ].reset_index(drop=True)
        if self.measured is None:
            return rows
        readings = self.measured.set_index("station")
        names = rows["station"].astype(str)
        for pollutant in AQ_VARIABLES.values():
            rows[pollutant] = names.map(readings[pollutant]).astype("float64")
        return rows


def build_snapshot(raw: RawLive) -> Snapshot:
    now = current_time(raw)
    fetched = dt.datetime.fromisoformat(raw.fetched_at)
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=dt.UTC)
    weather_meta = raw.forecast[0] if raw.forecast else {}
    provenance = {
        "air_quality": AIR_QUALITY_PROVENANCE,
        "weather": {
            "source": f"{raw.forecast_model} via the Open-Meteo Forecast API",
            "resolution": (
                "numerical weather prediction, 0.25 degree grid, hourly"
            ),
            "licence": "CC BY 4.0 (NOAA GFS, Open-Meteo)",
            "url": FORECAST_URL,
            "grid_point_example": {
                k: weather_meta.get(k)
                for k in ("latitude", "longitude", "elevation")
            },
        },
        "fetched_at": raw.fetched_at,
        "now": now.isoformat(),
        "timezone": raw.timezone,
    }
    readings = (
        measured.measurement_table(
            raw.measurements, raw.stations, pd.Timestamp(fetched)
        )
        if raw.measurements
        else None
    )
    if readings is not None:
        provenance["measurements"] = {
            **measured.PROVENANCE,
            "stations": len(readings),
        }
    return Snapshot(
        raw=raw,
        air_quality=air_quality_table(raw),
        weather=forecast_table(raw),
        now=now,
        fetched_at=fetched,
        provenance=provenance,
        city_weather=city_table(raw),
        rain_history=rain_table(raw),
        measured=readings,
    )


class SnapshotSource(Protocol):
    def get(self, *, force: bool = False) -> Snapshot: ...


class LiveSource:
    """TTL-cached fetches; on failure, serves the last snapshot."""

    def __init__(
        self,
        coordinates: pd.DataFrame,
        *,
        ttl_s: float = 600.0,
        waqi_token: str | None = None,
    ) -> None:
        self.coordinates = coordinates
        self.ttl_s = ttl_s
        self.waqi_token = waqi_token
        self._snapshot: Snapshot | None = None
        self._rain: tuple[float, list[dict[str, Any]]] | None = None
        self._lock = threading.Lock()

    def _fresh_rain(self) -> list[dict[str, Any]] | None:
        """The rain history if fetched within ``RAIN_HISTORY_TTL_S``.

        It changes slowly, and the latest hours come from the weather
        payload anyway.
        """
        if (
            self._rain is not None
            and 0 <= _time.time() - self._rain[0] < RAIN_HISTORY_TTL_S
        ):
            return self._rain[1]
        return None

    def get(self, *, force: bool = False) -> Snapshot:
        with self._lock:
            cached = self._snapshot
            if (
                cached is not None
                and not force
                and cached.age_seconds() < self.ttl_s
            ):
                return cached
            reused = self._fresh_rain()
            try:
                raw = fetch_raw(
                    self.coordinates,
                    rain_history=reused,
                    waqi_token=self.waqi_token,
                )
            except Exception as exc:
                if cached is None:
                    raise LiveUnavailable(
                        f"Open-Meteo unreachable: {exc}"
                    ) from exc
                log.warning(
                    "refresh failed (%s); serving the stale snapshot", exc
                )
                cached.provenance["stale"] = True
                return cached
            if reused is None and raw.rain_history is not None:
                # wall clock on purpose: a laptop asleep for days must
                # not keep an old history
                self._rain = (_time.time(), raw.rain_history)
            self._snapshot = build_snapshot(raw)
            log.info("live snapshot refreshed; now = %s", self._snapshot.now)
            return self._snapshot


class FixtureSource:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.snapshot = build_snapshot(RawLive.load(path))
        self.snapshot.provenance["fixture"] = str(path)

    def get(self, *, force: bool = False) -> Snapshot:
        return self.snapshot
