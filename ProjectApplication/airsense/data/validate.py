"""Hard checks on the raw station table.

Every check reports an error (the table is unusable) or a warning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from airsense.config import DataSpec

MAX_MISSING_FRACTION_WARNING = 0.10
DEWPOINT_TOLERANCE_C = 0.5


class DataValidationError(ValueError):
    """Raised by :func:`validate_stations` in strict mode on errors."""


@dataclass
class ValidationReport:
    missing: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_stations(
    df: pd.DataFrame, spec: DataSpec, *, strict: bool = True
) -> ValidationReport:
    """Check a frame from :func:`airsense.data.load.load_stations`."""
    errors: list[str] = []
    warnings: list[str] = []
    report = ValidationReport()

    required = spec.columns
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        errors.append(f"missing columns: {missing_cols}")
        report.errors = errors
        if strict:
            raise DataValidationError("\n".join(errors))
        return report

    # --- time dtype and zone ------------------------------------------
    time_dtype = df["time"].dtype
    if not isinstance(time_dtype, pd.DatetimeTZDtype):
        errors.append(f"time column must be tz-aware, got {time_dtype}")
    elif str(time_dtype.tz) != spec.timezone:
        errors.append(
            f"time zone is {time_dtype.tz}, expected {spec.timezone}"
        )

    # --- stations -----------------------------------------------------
    found = set(df["station"].dropna().astype(str).unique())
    unknown = sorted(found - set(spec.stations))
    absent = sorted(set(spec.stations) - found)
    if unknown:
        errors.append(f"unknown stations: {unknown}")
    if absent:
        errors.append(f"stations without data: {absent}")
    n_null_station = int(df["station"].isna().sum())
    if n_null_station:
        errors.append(f"{n_null_station} rows with a null station")

    # --- row count, duplicates, continuity ----------------------------
    if len(df) != spec.expected_rows:
        errors.append(f"row count {len(df)} != expected {spec.expected_rows}")
    n_dup = int(df.duplicated(["station", "time"]).sum())
    if n_dup:
        errors.append(f"{n_dup} duplicated (station, time) rows")
    if isinstance(time_dtype, pd.DatetimeTZDtype):
        expected = spec.time_index().to_numpy()
        for station, group in df.groupby("station", observed=True):
            times = group["time"].sort_values().to_numpy()
            if len(times) != len(expected):
                errors.append(
                    f"{station}: {len(times)} rows, expected {len(expected)}"
                )
            elif not np.array_equal(times, expected):
                errors.append(
                    f"{station}: hourly index is not continuous "
                    "over the period"
                )

    # --- wind direction labels ----------------------------------------
    wd = df[spec.wind_direction]
    bad_wd = int(
        (wd.notna() & ~wd.astype(object).isin(spec.compass_points)).sum()
    )
    if bad_wd:
        errors.append(
            f"{bad_wd} wind-direction values outside the 16 compass points"
        )

    # --- physical ranges ----------------------------------------------
    for col, (lo, hi) in spec.ranges.items():
        values = df[col]
        n_out = int(((values < lo) | (values > hi)).sum())
        if n_out:
            errors.append(f"{col}: {n_out} values outside [{lo}, {hi}]")
    if "TEMP" in df.columns and "DEWP" in df.columns:
        n_dew = int((df["TEMP"] < df["DEWP"] - DEWPOINT_TOLERANCE_C).sum())
        if n_dew:
            errors.append(
                f"{n_dew} rows with dew point above temperature "
                f"by > {DEWPOINT_TOLERANCE_C} C"
            )

    # --- missing values (informational) -------------------------------
    for col in [*spec.measurement_columns, spec.wind_direction]:
        n_missing = int(df[col].isna().sum())
        report.missing[col] = n_missing
        if len(df) and n_missing / len(df) > MAX_MISSING_FRACTION_WARNING:
            warnings.append(f"{col}: {n_missing / len(df):.1%} missing")

    report.errors = errors
    report.warnings = warnings
    if strict and errors:
        raise DataValidationError("\n".join(errors))
    return report
