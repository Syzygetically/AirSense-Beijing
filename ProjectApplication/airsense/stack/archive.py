"""Stacked-model forecasts for every hour of the 2013-2017 record.

A forecast for hour ``T`` at lead ``h`` uses the pollutants known at
``T - h`` and the weather observed at ``T``, as the notebook scores the
models, so it shows skill given perfect weather, not live skill. Hours
before 1 September 2016 are labelled train or val.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from airsense.stack.bundle import StackForecaster
from airsense.stack.contract import (
    AQI,
    POLLUTANTS,
    TARGET_FEATURES,
    TIMEZONE,
    design_matrix,
    issue_features,
    local_naive,
    target_features,
)
from airsense.stack.dataset import split_of
from airsense.stack.runtime import StackUnavailable

log = logging.getLogger(__name__)

VERSION_COLUMN = "model_version"
DEFAULT_LEADS: tuple[int, int] = (3, 24)
"""Lead times of the explorer's two layers (``est_a``, ``est_b``).

"""


def feature_tables(master: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Issue-time and target-time features of the whole record.

    The notebook's derived target-time columns are kept as written.
    """
    issue = issue_features(master[["time", "station", *POLLUTANTS, AQI]])
    target = target_features(master[["time", "station", *TARGET_FEATURES]])
    return issue, target


def forecast_for_keys(
    forecaster: StackForecaster,
    issue: pd.DataFrame,
    target: pd.DataFrame,
    keys: pd.DataFrame,
    pollutants: Iterable[str] = POLLUTANTS,
    *,
    complete_target: bool = False,
    threads: int | None = None,
) -> pd.DataFrame:
    """Forecasts for the ``keys`` rows (station, issue_time, horizon).

    NaN where the notebook would not have produced a row (see
    ``design_matrix`` for ``complete_target``). Adds the target ``time``
    in Beijing time; ``threads`` caps the models' OpenMP threads.
    """
    wanted = list(pollutants)
    X, servable = design_matrix(
        issue, target, keys, complete_target=complete_target
    )
    values = pd.DataFrame(
        np.nan, index=X.index, columns=wanted, dtype="float64"
    )
    if servable.any():
        values.loc[servable, wanted] = forecaster.predict(
            X[servable], wanted, threads=threads
        ).to_numpy()
    naive = local_naive(keys["issue_time"]) + pd.to_timedelta(
        keys["horizon"].to_numpy(), unit="h"
    )
    out = pd.DataFrame(
        {
            "time": naive.tz_localize(TIMEZONE),
            "station": keys["station"].astype(str).to_numpy(),
            "horizon": keys["horizon"].to_numpy(dtype="int8"),
        }
    )
    for pollutant in wanted:
        out[pollutant] = values[pollutant].to_numpy()
    return out


def archive_forecasts(
    master: pd.DataFrame,
    forecaster: StackForecaster,
    leads: Iterable[int] = DEFAULT_LEADS,
    *,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Forecasts at every (station, hour) for each lead in ``leads``.

    Columns: ``time`` (target hour), ``station``, ``horizon``, the six
    pollutants (float32, ug/m3), ``split`` and ``model_version``, which
    lets the export refuse a stale archive. Rows without a forecast are
    dropped.
    """
    issue, target = feature_tables(master)
    frames = []
    for lead in leads:
        keys = pd.DataFrame(
            {
                "station": master["station"].astype(str).to_numpy(),
                "issue_time": local_naive(master["time"]),
                "horizon": int(lead),
            }
        )
        part = forecast_for_keys(forecaster, issue, target, keys)
        part = part.dropna(subset=list(POLLUTANTS), how="all")
        frames.append(part)
        if progress:
            progress(f"lead {lead:>2} h: {len(part):,} forecasts")
    out = pd.concat(frames, ignore_index=True)
    out[list(POLLUTANTS)] = out[list(POLLUTANTS)].astype("float32")
    out["split"] = split_of(out["time"]).to_numpy()
    out[VERSION_COLUMN] = pd.Categorical([forecaster.version] * len(out))
    return out.sort_values(
        ["horizon", "station", "time"], kind="mergesort"
    ).reset_index(drop=True)


def write_archive(table: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False, engine="pyarrow")
    return path


def load_archive(path: Path, *, version: str | None = None) -> pd.DataFrame:
    """Read the archive, refusing one made by another ``version``."""
    if not path.exists():
        raise StackUnavailable(
            f"{path} is missing: run `airsense stack archive` first"
        )
    table = pd.read_parquet(path, engine="pyarrow")
    if version is not None:
        found = (
            sorted(table[VERSION_COLUMN].astype(str).unique())
            if VERSION_COLUMN in table.columns
            else ["an unversioned archive"]
        )
        if found != [version]:
            raise StackUnavailable(
                f"{path} holds forecasts of {', '.join(found)}, not of "
                f"{version}: run `airsense stack archive` again"
            )
    return table


def estimates_for_export(
    archive: pd.DataFrame, lead: int, pollutant: str = "PM2.5"
) -> pd.DataFrame:
    """``time, station, yhat`` of one lead time, for the export."""
    rows = archive[archive["horizon"] == lead]
    if rows.empty:
        raise StackUnavailable(
            f"the archive holds no forecasts at a lead time of {lead} h"
        )
    return pd.DataFrame(
        {
            "time": rows["time"].reset_index(drop=True),
            "station": rows["station"].astype(str).reset_index(drop=True),
            "yhat": rows[pollutant].astype("float64").reset_index(drop=True),
        }
    )
