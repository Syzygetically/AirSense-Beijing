"""Quantile maps from forecast weather to the models' training inputs.

Live forecasts use GFS weather. ``QuantileMap`` replaces each value by
the ERA5 value with the same cumulative probability (one curve per
variable, pooled over the 12 stations); ``StationMap`` then maps
temperature, pressure and wind speed from ERA5 onto each station's own
instruments. Precipitation and wind direction pass through unchanged.
``scripts/fit_bias.py`` and ``scripts/fit_station_map.py`` fit the maps.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MAPPED_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_speed_100m",
    "boundary_layer_height",
    "direct_radiation",
    "shortwave_radiation",
    "cloud_cover",
)
PASSTHROUGH_VARIABLES: tuple[str, ...] = (
    "precipitation",
    "wind_direction_10m",
    "wind_direction_100m",
)
DEFAULT_PROBABILITIES = np.linspace(0.0, 1.0, 201)
BOUNDED = {"relative_humidity_2m": (0.0, 100.0), "cloud_cover": (0.0, 100.0)}
NON_NEGATIVE = {
    "wind_speed_10m",
    "wind_speed_100m",
    "boundary_layer_height",
    "direct_radiation",
    "shortwave_radiation",
}


@dataclass
class QuantileMap:
    """Per-variable forecast and reanalysis quantiles on one grid."""

    probabilities: list[float]
    forecast: dict[str, list[float]]
    reanalysis: dict[str, list[float]]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def variables(self) -> list[str]:
        return list(self.forecast)

    def map_values(self, variable: str, values: Any) -> np.ndarray:
        """Map forecast values of one variable onto the reanalysis.

        Piecewise linear through the quantile pairs; beyond the fitted
        range the value is shifted by the difference at the nearest end,
        so extremes are not clipped. NaN stays NaN.
        """
        if variable not in self.forecast:
            return np.asarray(values, dtype="float64")
        x = np.asarray(values, dtype="float64")
        fq = np.asarray(self.forecast[variable], dtype="float64")
        rq = np.asarray(self.reanalysis[variable], dtype="float64")
        probs = np.asarray(self.probabilities, dtype="float64")
        # ties in the forecast quantiles (e.g. zeros at night for
        # radiation): one knot per unique value at the mean probability
        # of its block, so np.interp sees increasing abscissae
        uniq, inverse = np.unique(fq, return_inverse=True)
        p_knots = np.bincount(inverse, weights=probs) / np.bincount(inverse)
        r_knots = np.bincount(inverse, weights=rq) / np.bincount(inverse)
        out = np.full(x.shape, np.nan)
        ok = ~np.isnan(x)
        if len(uniq) < 2:
            out[ok] = x[ok] + (r_knots[0] - uniq[0])
            return out
        p = np.interp(x[ok], uniq, p_knots)
        mapped = np.interp(p, p_knots, r_knots)
        below = x[ok] < uniq[0]
        above = x[ok] > uniq[-1]
        mapped[below] = x[ok][below] + (r_knots[0] - uniq[0])
        mapped[above] = x[ok][above] + (r_knots[-1] - uniq[-1])
        if variable in BOUNDED:
            lo, hi = BOUNDED[variable]
            mapped = np.clip(mapped, lo, hi)
        elif variable in NON_NEGATIVE:
            mapped = np.clip(mapped, 0.0, None)
        out[ok] = mapped
        return out

    def apply(self, table: pd.DataFrame) -> pd.DataFrame:
        """A copy of the table with every mapped variable corrected."""
        out = table.copy()
        for variable in self.variables:
            if variable in out.columns:
                out[variable] = self.map_values(
                    variable, out[variable].to_numpy()
                ).astype("float32")
        return out

    def to_json(self) -> str:
        payload = {
            "probabilities": self.probabilities,
            "forecast": self.forecast,
            "reanalysis": self.reanalysis,
            "meta": self.meta,
        }
        return json.dumps(payload, indent=1)

    @classmethod
    def from_json(cls, text: str) -> QuantileMap:
        raw = json.loads(text)
        return cls(
            probabilities=[float(p) for p in raw["probabilities"]],
            forecast={
                k: [float(v) for v in vs] for k, vs in raw["forecast"].items()
            },
            reanalysis={
                k: [float(v) for v in vs]
                for k, vs in raw["reanalysis"].items()
            },
            meta=dict(raw.get("meta", {})),
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> QuantileMap:
        return cls.from_json(path.read_text(encoding="utf-8"))


def fit_quantile_map(
    forecast: pd.DataFrame,
    reanalysis: pd.DataFrame,
    *,
    variables: tuple[str, ...] = MAPPED_VARIABLES,
    probabilities: np.ndarray = DEFAULT_PROBABILITIES,
    meta: dict[str, Any] | None = None,
) -> QuantileMap:
    """Fit pooled per-variable curves where both tables have a value."""
    probs = np.asarray(probabilities, dtype="float64")
    fq: dict[str, list[float]] = {}
    rq: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    for variable in variables:
        if (
            variable not in forecast.columns
            or variable not in reanalysis.columns
        ):
            continue
        a = forecast[variable].to_numpy(dtype="float64")
        b = reanalysis[variable].to_numpy(dtype="float64")
        ok = ~np.isnan(a) & ~np.isnan(b)
        if ok.sum() < 100:
            continue
        fq[variable] = np.quantile(a[ok], probs).tolist()
        rq[variable] = np.quantile(b[ok], probs).tolist()
        counts[variable] = int(ok.sum())
    info: dict[str, Any] = {
        "fitted_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "n_pairs": counts,
        "passthrough": list(PASSTHROUGH_VARIABLES),
    }
    if meta:
        info.update(meta)
    return QuantileMap(
        probabilities=probs.tolist(), forecast=fq, reanalysis=rq, meta=info
    )


def residual_stats(
    forecast: pd.DataFrame, reanalysis: pd.DataFrame, qmap: QuantileMap
) -> pd.DataFrame:
    """Bias and RMSE per variable before and after mapping."""
    rows = []
    corrected = qmap.apply(forecast)
    for variable in qmap.variables:
        if (
            variable not in forecast.columns
            or variable not in reanalysis.columns
        ):
            continue
        raw = forecast[variable].to_numpy(dtype="float64")
        fixed = corrected[variable].to_numpy(dtype="float64")
        ref = reanalysis[variable].to_numpy(dtype="float64")
        ok = ~np.isnan(raw) & ~np.isnan(ref)
        rows.append(
            {
                "variable": variable,
                "n": int(ok.sum()),
                "bias_before": float((raw[ok] - ref[ok]).mean()),
                "bias_after": float((fixed[ok] - ref[ok]).mean()),
                "rmse_before": float(
                    np.sqrt(((raw[ok] - ref[ok]) ** 2).mean())
                ),
                "rmse_after": float(
                    np.sqrt(((fixed[ok] - ref[ok]) ** 2).mean())
                ),
            }
        )
    return pd.DataFrame(rows).set_index("variable")


STATION_VARIABLES: dict[str, str] = {
    "TEMP": "temperature_2m",
    "PRES": "surface_pressure",
    "WSPM": "wind_speed_10m",
}
"""Station measurement .the reanalysis variable standing in for it.

Dew point is left out: on the held-out year its mapping made the bias
worse (+0.05 -> +0.62 degC).
"""


@dataclass
class StationMap:
    """Second stage: ERA5 at a station's grid point annd its instruments.

    Removes site effects such as Dingling's pressure, 6 hPa below its
    grid cell: one curve per station for temperature, pressure and wind
    speed, fitted on the training years.
    """

    stations: dict[str, QuantileMap]
    meta: dict[str, Any] = field(default_factory=dict)

    def apply(self, table: pd.DataFrame) -> pd.DataFrame:
        """A copy of the table with the station curves applied."""
        out = table.copy()
        names = out["station"].astype(str).to_numpy()
        for station, qmap in self.stations.items():
            rows = names == station
            if not rows.any():
                continue
            for variable in qmap.variables:
                if variable in out.columns:
                    values = out[variable].to_numpy(dtype="float64", copy=True)
                    values[rows] = qmap.map_values(variable, values[rows])
                    out[variable] = values.astype("float32")
        return out

    def to_json(self) -> str:
        payload = {
            "meta": self.meta,
            "stations": {
                name: {
                    "probabilities": q.probabilities,
                    "forecast": q.forecast,
                    "reanalysis": q.reanalysis,
                }
                for name, q in self.stations.items()
            },
        }
        return json.dumps(payload, indent=1)

    @classmethod
    def from_json(cls, text: str) -> StationMap:
        raw = json.loads(text)
        stations = {
            name: QuantileMap.from_json(json.dumps(body))
            for name, body in raw["stations"].items()
        }
        return cls(stations=stations, meta=dict(raw.get("meta", {})))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> StationMap:
        return cls.from_json(path.read_text(encoding="utf-8"))


def fit_station_map(
    reanalysis: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    probabilities: np.ndarray = DEFAULT_PROBABILITIES,
    meta: dict[str, Any] | None = None,
) -> StationMap:
    """Fit one curve per station and variable on row-aligned tables.

    ``observed`` holds the station measurements under the reanalysis
    names of ``STATION_VARIABLES``.
    """
    variables = tuple(STATION_VARIABLES.values())
    names = reanalysis["station"].astype(str).to_numpy()
    stations: dict[str, QuantileMap] = {}
    for station in dict.fromkeys(names):
        rows = names == station
        stations[station] = fit_quantile_map(
            reanalysis.loc[rows],
            observed.loc[rows],
            variables=variables,
            probabilities=probabilities,
        )
    info: dict[str, Any] = {
        "fitted_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "variables": dict(STATION_VARIABLES),
        "passthrough": ["dew_point_2m", "precipitation", "wind_direction_10m"],
    }
    if meta:
        info.update(meta)
    return StationMap(stations=stations, meta=info)
