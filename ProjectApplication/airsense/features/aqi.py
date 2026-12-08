"""China AQI from concentrations (HJ 633-2026).

Inputs are in ug/m3 for every pollutant (CO included, as in the
dataset); the tables convert to mg/m3 where the standard uses it.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel

from airsense.config import get_settings

Averaging = Literal["realtime", "daily"]

DEFAULT_STANDARD = "hj633-2026"


class Breakpoints(BaseModel):
    unit: str = "ug/m3"
    values: list[float]
    above_max_iaqi: float | None = None


class Category(BaseModel):
    max: float
    level: int
    zh: str
    en: str


class AqiTables(BaseModel):
    iaqi_levels: list[float]
    breakpoints: dict[str, Breakpoints]
    realtime: dict[str, str]
    daily: dict[str, str]
    categories: list[Category]


@lru_cache(maxsize=1)
def load_tables() -> AqiTables:
    cfg = get_settings().config_dir / "aqi.yaml"
    with open(cfg, encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    return AqiTables.model_validate(raw)


def _table_key(pollutant: str, averaging: Averaging, tables: AqiTables) -> str:
    mapping = tables.realtime if averaging == "realtime" else tables.daily
    if pollutant not in mapping:
        raise KeyError(f"no {averaging} rule for pollutant {pollutant!r}")
    return mapping[pollutant]


def _to_table_unit(conc_ugm3: np.ndarray, unit: str) -> np.ndarray:
    if unit == "ug/m3":
        return conc_ugm3
    if unit == "mg/m3":
        return conc_ugm3 / 1000.0
    raise ValueError(f"unknown unit {unit}")


def iaqi(
    conc_ugm3: Any, pollutant: str, *, averaging: Averaging = "realtime"
) -> np.ndarray:
    """Individual AQI, rounded per the standard; NaN if input is NaN."""
    tables = load_tables()
    bp = tables.breakpoints[_table_key(pollutant, averaging, tables)]
    c = _to_table_unit(np.asarray(conc_ugm3, dtype="float64"), bp.unit)
    levels = np.asarray(tables.iaqi_levels[: len(bp.values)], dtype="float64")
    bounds = np.asarray(bp.values, dtype="float64")
    out = np.full(c.shape, np.nan)
    valid = ~np.isnan(c) & (c >= 0)
    # piecewise linear interpolation between breakpoints
    idx = np.clip(
        np.searchsorted(bounds, c, side="right") - 1, 0, len(bounds) - 2
    )
    lo, hi = bounds[idx], bounds[idx + 1]
    ilo, ihi = levels[idx], levels[idx + 1]
    inside = valid & (c <= bounds[-1])
    out[inside] = ((ihi - ilo) / (hi - lo) * (c - lo) + ilo)[inside]
    above = valid & (c > bounds[-1])
    if bp.above_max_iaqi is not None:
        out[above] = bp.above_max_iaqi
    else:
        out[above] = tables.iaqi_levels[-1]  # capped at 500
    out = np.ceil(out - 1e-09)
    return out


def aqi(
    concentrations: Mapping[str, Any], *, averaging: Averaging = "realtime"
) -> tuple[np.ndarray, pd.DataFrame]:
    """AQI as the max of the available IAQIs, plus the IAQI table."""
    table = pd.DataFrame(
        {p: iaqi(v, p, averaging=averaging) for p, v in concentrations.items()}
    )
    values = table.max(axis=1, skipna=True).to_numpy()
    return values, table


def primary_pollutants(iaqi_table: pd.DataFrame) -> pd.Series:
    """'+'-joined pollutants with the top IAQI if AQI > 50, else ''."""
    maxima = iaqi_table.max(axis=1, skipna=True)
    is_max = iaqi_table.eq(maxima, axis=0) & iaqi_table.notna()
    names = is_max.apply(
        lambda row: "+".join(iaqi_table.columns[row.to_numpy()]), axis=1
    )
    return names.where(maxima > 50, "")


def category(aqi_values: Any) -> pd.DataFrame:
    """Level (1-6, 0 for NaN) and Chinese and English names per AQI."""
    cats = load_tables().categories
    a = np.asarray(aqi_values, dtype="float64")
    edges = [c.max for c in cats]
    level = np.full(a.shape, 0, dtype="int8")
    valid = ~np.isnan(a)
    level[valid] = np.searchsorted(edges, a[valid], side="left") + 1
    level = np.clip(level, 0, len(cats))
    lookup = {c.level: c for c in cats}
    return pd.DataFrame(
        {
            "level": level,
            "zh": [lookup[lv].zh if lv else "" for lv in level],
            "en": [lookup[lv].en if lv else "" for lv in level],
        }
    )
