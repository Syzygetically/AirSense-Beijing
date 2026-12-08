"""Open-Meteo requests and ERA5 archive pulls with recorded metadata."""

from __future__ import annotations

import json
import logging
import time as _time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_ARCHIVE_URL = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)
DEFAULT_TIMEZONE = "Asia/Shanghai"
DEFAULT_HOURLY: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_speed_100m",
    "wind_direction_100m",
    "boundary_layer_height",
    "direct_radiation",
    "shortwave_radiation",
    "cloud_cover",
)


def fetch_json(
    url: str,
    params: dict[str, Any],
    *,
    session: requests.Session | None = None,
    timeout: int = 60,
    max_attempts: int = 3,
    retry_wait_s: float = 5.0,
) -> dict[str, Any]:
    """GET a JSON payload; retry on 429, 5xx and bad JSON."""
    client = session if session is not None else requests.Session()
    try:
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.get(url, params=params, timeout=timeout)
                if (
                    response.status_code in (429, 500, 502, 503, 504)
                    and attempt < max_attempts
                ):
                    raise requests.HTTPError(
                        f"HTTP {response.status_code}", response=response
                    )
                response.raise_for_status()
                payload: dict[str, Any] = response.json()
            except (requests.RequestException, ValueError) as exc:
                if attempt == max_attempts:
                    raise
                wait = retry_wait_s * attempt
                log.warning(
                    "Open-Meteo request failed (%s); retrying in %.0f s",
                    exc,
                    wait,
                )
                _time.sleep(wait)
                continue
            if payload.get("error"):
                raise RuntimeError(
                    f"Open-Meteo error: {payload.get('reason')}"
                )
            return payload
    finally:
        if session is None:
            client.close()
    raise AssertionError("unreachable")


def payload_table(payload: dict[str, Any], timezone: str) -> pd.DataFrame:
    """A payload's ``hourly`` block: local ``time``, float32 values."""
    table = pd.DataFrame(payload["hourly"])
    table["time"] = pd.to_datetime(table["time"]).dt.tz_localize(timezone)
    for col in table.columns:
        if col != "time":
            table[col] = pd.to_numeric(table[col], errors="coerce").astype(
                "float32"
            )
    return table


def fetch_archive(
    lat: float,
    lon: float,
    start: str,
    end: str,
    *,
    hourly: tuple[str, ...] = DEFAULT_HOURLY,
    timezone: str = DEFAULT_TIMEZONE,
    session: requests.Session | None = None,
    timeout: int = 180,
    url: str = ARCHIVE_URL,
    max_attempts: int = 4,
    retry_wait_s: float = 20.0,
    models: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Hourly data for one point from an Open-Meteo archive endpoint.

    ``url`` is the ERA5 archive or ``FORECAST_ARCHIVE_URL`` (archived
    model forecasts). Returns the table (local ``time``, wind in m/s)
    and Open-Meteo's metadata plus the request and the fetch time.
    """
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(hourly),
        "timezone": timezone,
        "wind_speed_unit": "ms",
    }
    if models:
        # e.g. "gfs_seamless" on the historical-forecast endpoint
        params["models"] = models
    payload = fetch_json(
        url,
        params,
        session=session,
        timeout=timeout,
        max_attempts=max_attempts,
        retry_wait_s=retry_wait_s,
    )
    table = payload_table(payload, timezone)

    meta = {k: v for k, v in payload.items() if k != "hourly"}
    meta["request"] = params
    meta["fetched_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    log.info(
        "fetched %d rows for grid point %.3f N %.3f E (elevation %s m)",
        len(table),
        meta.get("latitude", float("nan")),
        meta.get("longitude", float("nan")),
        meta.get("elevation"),
    )
    return table, meta


def save_archive(
    table: pd.DataFrame, meta: dict[str, Any], out_dir: Path, name: str
) -> tuple[Path, Path]:
    """Write ``<name>.parquet`` and ``<name>.meta.json`` together."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{name}.parquet"
    meta_path = out_dir / f"{name}.meta.json"
    table.to_parquet(parquet_path, index=False, engine="pyarrow")
    meta_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )
    return parquet_path, meta_path


def station_coordinates(external_dir: Path) -> pd.DataFrame:
    """``data/external/stations.csv`` indexed by station name."""
    table = pd.read_csv(external_dir / "stations.csv")
    required = {"station", "lat", "lon"}
    if not required <= set(table.columns):
        raise ValueError(f"stations.csv must have columns {sorted(required)}")
    return table.set_index("station")


def fetch_all_stations(
    coordinates: pd.DataFrame,
    out_dir: Path,
    start: str,
    end: str,
    *,
    skip_existing: bool = True,
    pause_s: float = 5.0,
) -> list[Path]:
    """Pull each station's ERA5 archive into ``<station>.parquet``."""
    written: list[Path] = []
    with requests.Session() as session:
        for station, row in coordinates.iterrows():
            target = out_dir / f"{station}.parquet"
            if skip_existing and target.exists():
                log.info("%s: already present", station)
                written.append(target)
                continue
            table, meta = fetch_archive(
                float(row["lat"]),
                float(row["lon"]),
                start,
                end,
                session=session,
            )
            meta["station"] = str(station)
            meta["requested"] = {
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
            }
            parquet_path, _ = save_archive(table, meta, out_dir, str(station))
            written.append(parquet_path)
            _time.sleep(pause_s)
    return written


def load_era5(
    data_dir: Path,
    stations: list[str],
    *,
    expected_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Long table (time, station, variables) sorted by station, time."""
    frames = []
    for station in stations:
        path = data_dir / "raw" / "era5" / f"{station}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `airsense era5`")
        table = pd.read_parquet(path)
        if expected_index is not None and (
            len(table) != len(expected_index)
            or not (
                table["time"].to_numpy() == expected_index.to_numpy()
            ).all()
        ):
            raise ValueError(
                f"{station}: ERA5 table does not cover the expected "
                "hourly index"
            )
        table.insert(1, "station", station)
        frames.append(table)
    out = pd.concat(frames, ignore_index=True)
    out["station"] = pd.Categorical(out["station"], categories=stations)
    return out.sort_values(["station", "time"], kind="mergesort").reset_index(
        drop=True
    )
