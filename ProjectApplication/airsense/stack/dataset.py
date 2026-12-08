"""The cleaned hourly table, the forecaster's historical input.

``master_features_base.csv`` is the table the notebook trains from
(build_base_features); ``valid_target_mask.csv`` flags genuine sensor
readings. Both are only read; the app keeps a Parquet copy in
``data/interim``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from airsense.stack.contract import (
    AQI,
    POLLUTANTS,
    STATION_LATLON,
    STATIONS,
    TARGET_FEATURES,
    TARGET_INPUTS,
    TIMEZONE,
    model_aqi,
    target_features,
)
from airsense.stack.runtime import StackUnavailable

NOTEBOOK = "AirSense_new.ipynb"
MODELS_DIR = "Models_new"
MASTER_CSV = "Preprocessing_new/master_features_base.csv"
MASK_CSV = "Preprocessing_new/valid_target_mask.csv"
PREDICTIONS_CSV = "Preprocessing_new/test_predictions_stack.csv"
HOURS_PER_STATION = 35_064
SPLITS: tuple[str, ...] = ("train", "val", "test")
SPLIT_STARTS: dict[str, str] = {
    "train": "2013-03-01",
    "val": "2016-03-01",
    "test": "2016-09-01",
}
"""Chronological split by target time (load_station_data).

The test half-year ends on 2017-02-28.
"""


def valid_column(pollutant: str) -> str:
    return f"valid_{pollutant}"


MASTER_COLUMNS: tuple[str, ...] = (
    "time",
    "station",
    "split",
    *POLLUTANTS,
    *(valid_column(p) for p in POLLUTANTS),
    AQI,
    *TARGET_FEATURES,
)


def _local(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.tz_localize(TIMEZONE)


def read_team_master(team_dir: Path) -> pd.DataFrame:
    """Read and check the table, sorted by station and time.

    """
    master_path, mask_path = team_dir / MASTER_CSV, team_dir / MASK_CSV
    for path in (master_path, mask_path):
        if not path.exists():
            raise StackUnavailable(f"{path} not found in the folder")
    master = pd.read_csv(master_path).rename(columns={"datetime": "time"})
    mask = pd.read_csv(mask_path).rename(columns={"datetime": "time"})
    wanted = ("time", "station", "split", *POLLUTANTS, AQI, *TARGET_FEATURES)
    lacking = [c for c in wanted if c not in master.columns]
    if lacking:
        raise StackUnavailable(f"{MASTER_CSV} lacks the columns {lacking}")
    master["time"], mask["time"] = _local(master["time"]), _local(mask["time"])
    master["station"] = master["station"].astype(str)
    master = master.sort_values(
        ["station", "time"], kind="mergesort"
    ).reset_index(drop=True)
    if sorted(master["station"].unique()) != list(STATIONS):
        raise StackUnavailable(
            f"{MASTER_CSV}: stations differ from the contract"
        )
    counts = master.groupby("station")["time"].agg(["size", "nunique"])
    complete = (counts["size"] == HOURS_PER_STATION) & (
        counts["nunique"] == HOURS_PER_STATION
    )
    if not complete.all():
        raise StackUnavailable(
            f"{MASTER_CSV}: expected {HOURS_PER_STATION} hours per station"
        )
    if not set(master["split"].unique()) <= set(SPLITS):
        raise StackUnavailable(f"{MASTER_CSV}: unknown split labels")
    expected = np.array([STATION_LATLON[s] for s in master["station"]])
    if not np.allclose(
        master[["lat", "lon"]].to_numpy(dtype="float64"), expected, atol=1e-9
    ):
        raise StackUnavailable(
            f"{MASTER_CSV}: station coordinates differ from the contract"
        )
    recomputed = model_aqi(master)
    stored = master[AQI].to_numpy(dtype="float64")
    same_gaps = bool((np.isnan(recomputed) == np.isnan(stored)).all())
    if not same_gaps or not np.allclose(
        recomputed, stored, atol=1e-6, equal_nan=True
    ):
        raise StackUnavailable(
            f"{MASTER_CSV}: the AQI column no longer follows the contract"
        )
    if not (split_of(master["time"]) == master["split"]).all():
        raise StackUnavailable(
            f"{MASTER_CSV}: the split column does not follow the dates in "
            "SPLIT_STARTS"
        )
    derived = target_features(master[["time", "station", *TARGET_INPUTS]])
    for name in TARGET_FEATURES:
        ours = derived[name].to_numpy(dtype="float32")
        theirs = master[name].to_numpy(dtype="float32")
        if not np.array_equal(ours, theirs, equal_nan=True):
            raise StackUnavailable(
                f"{MASTER_CSV}: the column {name} is not what "
                "airsense.stack.contract computes from the raw inputs; the "
                "notebook's formula has changed and the contract must follow "
                "it before this delivery can be served"
            )
    flags = mask.rename(columns={p: valid_column(p) for p in POLLUTANTS})
    flags["station"] = flags["station"].astype(str)
    merged = master.merge(
        flags[["time", "station", *(valid_column(p) for p in POLLUTANTS)]],
        on=["time", "station"],
        how="left",
        validate="one_to_one",
    )
    for pollutant in POLLUTANTS:
        column = valid_column(pollutant)
        if merged[column].isna().any():
            raise StackUnavailable(
                f"{MASK_CSV} does not cover every row of {MASTER_CSV}"
            )
        merged[column] = merged[column].astype(bool)
    out = merged[list(MASTER_COLUMNS)].sort_values(
        ["station", "time"], kind="mergesort"
    )
    return out.reset_index(drop=True)


def write_master(table: pd.DataFrame, path: Path) -> Path:
    """Write through a temp file so a failure keeps the old table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    table.to_parquet(staged, index=False, engine="pyarrow")
    staged.replace(path)
    return path


def load_master(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise StackUnavailable(
            f"{path} is missing: run "
            "`airsense stack import --from <folder>` first"
        )
    return pd.read_parquet(path, engine="pyarrow")


def split_of(time: pd.Series) -> pd.Series:
    """Split label of each target time, as the notebook assigns it."""
    local = pd.DatetimeIndex(time).tz_convert(TIMEZONE).tz_localize(None)
    labels = np.full(len(local), "train", dtype=object)
    labels[local >= pd.Timestamp(SPLIT_STARTS["val"])] = "val"
    labels[local >= pd.Timestamp(SPLIT_STARTS["test"])] = "test"
    return pd.Series(labels, index=time.index, name="split")
