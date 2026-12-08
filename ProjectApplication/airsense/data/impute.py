"""Imputation of the weather features; targets are never touched.

Gaps of 3 h or less are interpolated per station; TEMP, PRES and DEWP
gaps of 4-24 h take the cross-station median; missing rain becomes 0;
wind direction is interpolated as a unit vector, with a calm flag; each
treated column gets a ``*_missing`` flag.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from airsense.config import DataSpec
from airsense.features.wind import (
    DEFAULT_CALM_THRESHOLD_MS,
    compass_to_degrees,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImputationPolicy:
    max_interp_hours: int = 3
    interp_columns: tuple[str, ...] = ("TEMP", "PRES", "DEWP", "WSPM")
    cross_station_columns: tuple[str, ...] = ("TEMP", "PRES", "DEWP")
    cross_station_max_gap_hours: int = 24
    cross_station_min_stations: int = 6
    rain_column: str = "RAIN"
    calm_threshold_ms: float = DEFAULT_CALM_THRESHOLD_MS
    flagged_columns: tuple[str, ...] = field(
        default=("TEMP", "PRES", "DEWP", "WSPM", "RAIN", "wd")
    )


def gap_lengths(isna: np.ndarray, group: np.ndarray) -> np.ndarray:
    """NaN run length per position (0 if observed), reset per group."""
    n = len(isna)
    if n == 0:
        return np.zeros(0, dtype="int64")
    change = np.ones(n, dtype=bool)
    change[1:] = (isna[1:] != isna[:-1]) | (group[1:] != group[:-1])
    run_id = np.cumsum(change) - 1
    lengths: np.ndarray = np.bincount(run_id)[run_id]
    lengths[~isna] = 0
    return lengths


def _interpolate_short_gaps(
    out: pd.DataFrame,
    col: str,
    group_key: list[str],
    gap: np.ndarray,
    max_hours: int,
) -> int:
    missing = out[col].isna().to_numpy()
    accept = missing & (gap <= max_hours)
    if not accept.any():
        return 0
    filled = out.groupby(group_key, observed=True)[col].transform(
        lambda s: s.interpolate(method="linear", limit_area="inside")
    )
    out.loc[accept, col] = filled[accept].astype("float32")
    return int(accept.sum())


def impute_features(
    df: pd.DataFrame, spec: DataSpec, policy: ImputationPolicy | None = None
) -> pd.DataFrame:
    """Imputed copy plus ``wd_deg``, ``calm`` and the missing flags.

    ``df`` must come from :func:`airsense.data.load.load_stations`
    (sorted by station, time).
    """
    policy = policy or ImputationPolicy()
    out = df.copy()
    targets_before = out[spec.pollutants].copy()
    group_key = ["station"]
    station_codes = out["station"].cat.codes.to_numpy()

    for col in policy.flagged_columns:
        if col in out.columns:
            out[f"{col}_missing"] = out[col].isna().astype("int8")

    # 1. short gaps: linear interpolation within station
    for col in policy.interp_columns:
        gap = gap_lengths(out[col].isna().to_numpy(), station_codes)
        n = _interpolate_short_gaps(
            out, col, group_key, gap, policy.max_interp_hours
        )
        log.info(
            "%s: interpolated %d cells (gaps <= %d h)",
            col,
            n,
            policy.max_interp_hours,
        )

    # 2. medium gaps of spatially smooth variables: same-hour
    #    cross-station median
    for col in policy.cross_station_columns:
        gap = gap_lengths(out[col].isna().to_numpy(), station_codes)
        missing = out[col].isna().to_numpy()
        by_time = out.groupby("time", observed=True)[col]
        median = by_time.transform("median").to_numpy()
        count = by_time.transform("count").to_numpy()
        accept = (
            missing
            & (gap <= policy.cross_station_max_gap_hours)
            & (count >= policy.cross_station_min_stations)
        )
        out.loc[accept, col] = median[accept].astype("float32")
        log.info(
            "%s: cross-station median for %d cells", col, int(accept.sum())
        )

    # 3. rain: missing -> 0 (flag kept)
    if policy.rain_column in out.columns:
        out[policy.rain_column] = (
            out[policy.rain_column].fillna(0.0).astype("float32")
        )

    # 4. wind direction as a unit vector, interpolated over short gaps;
    #    speed stays raw
    deg = compass_to_degrees(out[spec.wind_direction])
    rad = np.deg2rad(deg.astype("float64"))
    out["_ux"] = (-np.sin(rad)).astype("float32")
    out["_vy"] = (-np.cos(rad)).astype("float32")
    gap = gap_lengths(deg.isna().to_numpy(), station_codes)
    for comp in ("_ux", "_vy"):
        _interpolate_short_gaps(
            out, comp, group_key, gap, policy.max_interp_hours
        )
    ux = out["_ux"].to_numpy(dtype="float64")
    vy = out["_vy"].to_numpy(dtype="float64")
    direction = (np.degrees(np.arctan2(-ux, -vy)) + 360.0) % 360.0
    out["wd_deg"] = np.where(np.isnan(ux), np.nan, direction).astype("float32")
    out = out.drop(columns=["_ux", "_vy"])
    out["calm"] = (
        (out["WSPM"] < policy.calm_threshold_ms).fillna(False).astype("int8")
    )

    changed = (
        (out[spec.pollutants].fillna(-1) != targets_before.fillna(-1))
        .to_numpy()
        .any()
    )
    if changed:
        raise AssertionError("imputation modified a target column")
    return out
