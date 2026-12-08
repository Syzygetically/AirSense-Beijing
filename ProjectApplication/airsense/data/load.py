"""Load the raw UCI station files into one frame and save it as Parquet.

The interim table has 14 columns: ``time`` (Asia/Shanghai),
``station`` (category), six pollutants and five weather columns
(float32) and ``wd`` (16 compass points, NaN when missing).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from airsense.config import DataSpec

log = logging.getLogger(__name__)

STATION_FILE_RE = re.compile(
    r"^PRSA_Data_(?P<station>[A-Za-z]+)_\d{8}-\d{8}\.csv$"
)
RAW_TIME_COLUMNS = ["year", "month", "day", "hour"]


def station_files(stations_dir: Path, spec: DataSpec) -> list[Path]:
    """Sorted list of raw station files; raises if none are present."""
    files = sorted(stations_dir.glob(spec.raw.file_glob))
    if not files:
        raise FileNotFoundError(
            f"no files matching {spec.raw.file_glob!r} in {stations_dir}; "
            "run `airsense download`"
        )
    return files


def station_from_filename(path: Path) -> str:
    match = STATION_FILE_RE.match(path.name)
    if match is None:
        raise ValueError(f"unexpected raw file name: {path.name}")
    return match.group("station")


def read_station_csv(path: Path, spec: DataSpec) -> pd.DataFrame:
    """Read one raw CSV in the interim schema; ``wd`` stays a string."""
    raw = pd.read_csv(path, na_values=["NA"], keep_default_na=True)
    required = {
        *RAW_TIME_COLUMNS,
        "station",
        spec.wind_direction,
        *spec.measurement_columns,
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    time = pd.to_datetime(raw[RAW_TIME_COLUMNS]).dt.tz_localize(spec.timezone)
    out = pd.DataFrame(
        {"time": time, "station": raw["station"].astype("string")}
    )
    for col in spec.measurement_columns:
        out[col] = pd.to_numeric(raw[col], errors="coerce").astype("float32")
    out[spec.wind_direction] = raw[spec.wind_direction].astype("string")

    file_station = station_from_filename(path)
    stations_in_file = set(out["station"].dropna().unique())
    if stations_in_file != {file_station}:
        raise ValueError(
            f"{path.name}: station column {stations_in_file} "
            f"!= file name {file_station}"
        )
    return out


def load_stations(stations_dir: Path, spec: DataSpec) -> pd.DataFrame:
    """Load all raw station files, sorted by station then time."""
    frames = [
        read_station_csv(p, spec) for p in station_files(stations_dir, spec)
    ]
    df = pd.concat(frames, ignore_index=True)
    unknown = sorted(set(df["station"].dropna().unique()) - set(spec.stations))
    if unknown:
        raise ValueError(
            f"stations not listed in configs/data.yaml: {unknown}"
        )
    df["station"] = pd.Categorical(
        df["station"].astype(object), categories=spec.stations
    )
    df = df.sort_values(["station", "time"], kind="mergesort").reset_index(
        drop=True
    )
    log.info("loaded %d rows from %d files", len(df), len(frames))
    return df[spec.columns]


def finalize_types(df: pd.DataFrame, spec: DataSpec) -> pd.DataFrame:
    """Make ``wd`` categorical (validation has checked the labels)."""
    out = df.copy()
    out[spec.wind_direction] = pd.Categorical(
        out[spec.wind_direction].astype(object), categories=spec.compass_points
    )
    return out


def write_interim(df: pd.DataFrame, data_dir: Path, spec: DataSpec) -> Path:
    path = data_dir / spec.interim.stations_file
    path.parent.mkdir(parents=True, exist_ok=True)
    finalize_types(df, spec).to_parquet(path, index=False, engine="pyarrow")
    log.info("wrote %s (%d rows)", path, len(df))
    return path


def read_interim(data_dir: Path, spec: DataSpec) -> pd.DataFrame:
    path = data_dir / spec.interim.stations_file
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `airsense build`")
    return pd.read_parquet(path, engine="pyarrow")
