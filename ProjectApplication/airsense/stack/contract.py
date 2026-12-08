"""Input contract of the stacked models.

One training row per (station, issue time ``t``, lead time ``h``):

* 44 issue-time columns: the six pollutants and the notebook's AQI at
  ``t`` and ``t-1, t-3, t-6, t-12, t-24`` h, plus the mean and maximum
  of that AQI over ``t-2 .. t``;
* 27 target-time columns at ``t+h``: station coordinates and weather,
  wind, humidity, rain, calendar and dispersion terms, and four ERA5
  variables at one grid point;
* ``horizon`` (1-24) and ``station_id``.


"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

TIMEZONE = "Asia/Shanghai"
POLLUTANTS: tuple[str, ...] = ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")
AQI = "AQI"
LAG_STEPS: tuple[int, ...] = (1, 3, 6, 12, 24)
HORIZONS: tuple[int, ...] = tuple(range(1, 25))
MAX_HORIZON = HORIZONS[-1]
REQUIRED_LAG = "PM2.5_lag24"
"""Rows without this value are not served, as in training.

``build_forecast_dataset`` drops them.
"""

STATION_LATLON: dict[str, tuple[float, float]] = {
    "Aotizhongxin": (39.9820, 116.3970),
    "Changping": (40.2170, 116.2300),
    "Dingling": (40.3002, 116.2325),
    "Dongsi": (39.9386, 116.4350),
    "Guanyuan": (39.9374, 116.3694),
    "Gucheng": (39.9135, 116.1956),
    "Huairou": (40.3084, 116.6470),
    "Nongzhanguan": (39.9470, 116.4703),
    "Shunyi": (40.1770, 116.6643),
    "Tiantan": (39.8880, 116.4173),
    "Wanliu": (39.9870, 116.2870),
    "Wanshouxigong": (39.9100, 116.3600),
}
"""Coordinates the models were trained with (BEIJING_STATIONS).

They are model inputs: keep them if the app's station table changes.
"""

STATIONS: tuple[str, ...] = tuple(sorted(STATION_LATLON))
STATION_ID: dict[str, int] = {name: i for i, name in enumerate(STATIONS)}
"""Category codes pandas gave the sorted station names.

``prepare_model_data`` makes them; each bundle stores the names, in
code order, as ``station_categories``.
"""

ERA5_POINT: tuple[float, float] = (40.0, 116.5)
"""Grid point of the Open-Meteo ERA5 file.

The four ``era5_*`` inputs are therefore city-wide.
"""

IAQI_LEVELS: tuple[float, ...] = (0, 50, 100, 150, 200, 300, 400, 500)
MODEL_AQI_BREAKPOINTS: dict[str, tuple[float, ...]] = {
    "PM2.5": (0, 35, 75, 115, 150, 250, 350, 500),
    "PM10": (0, 50, 150, 250, 350, 420, 500, 600),
    "SO2": (0, 150, 500, 650, 800, 1600, 2100, 2620),
    "NO2": (0, 100, 200, 700, 1200, 2340, 3090, 3840),
    # mg/m3: the dataset's ug/m3 are divided by 1000
    "CO": (0, 5, 10, 35, 60, 90, 120, 150),
    "O3": (0, 160, 200, 300, 400, 800, 1000, 1200),
}
"""Breakpoints of the notebook's AQI feature (HJ 633-2012).

As in ``calculate_aqi``. The AQI the app shows follows HJ 633-2026
(``airsense.features.aqi``); the two must not be mixed.
"""

RUSH_HOURS: frozenset[int] = frozenset({7, 8, 9, 17, 18, 19})
HEATING_START_DOY = 319  # 15 November in a common year
HEATING_END_DOY = 74  # 15 March in a common year

WEATHER_INPUTS: tuple[str, ...] = (
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "U",
    "V",
    "WSPM",
)
ERA5_INPUTS: tuple[str, ...] = (
    "era5_pbl",
    "era5_radiation",
    "era5_rh",
    "era5_cloud",
)
TARGET_INPUTS: tuple[str, ...] = (*WEATHER_INPUTS, *ERA5_INPUTS)
"""Columns a target-time table must carry; the rest is derived."""

ISSUE_FEATURES: tuple[str, ...] = (
    *(
        name
        for base in (*POLLUTANTS, AQI)
        for name in (base, *(f"{base}_lag{k}" for k in LAG_STEPS))
    ),
    "AQI_roll3_mean",
    "AQI_roll3_max",
)
TARGET_FEATURES: tuple[str, ...] = (
    "lat",
    "lon",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "U",
    "V",
    "WSPM",
    "temp_dewp_spread",
    "calc_rh",
    "rain_ewma_12h",
    "rain_ewma_24h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_rush_hour",
    "is_heating_season",
    "era5_pbl",
    "era5_radiation",
    "era5_rh",
    "era5_cloud",
    "dispersion_index",
)
INTEGER_FEATURES: tuple[str, ...] = ("horizon", "station_id")
FEATURES: tuple[str, ...] = (
    *ISSUE_FEATURES,
    *TARGET_FEATURES,
    *INTEGER_FEATURES,
)
"""The 73 model inputs in training order; each bundle must match."""


def local_naive(time: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Beijing wall-clock timestamps without a zone.

    Naive input is taken as Beijing time.
    """
    index = pd.DatetimeIndex(time)
    if index.tz is not None:
        index = index.tz_convert(TIMEZONE).tz_localize(None)
    return index


def model_aqi(table: pd.DataFrame) -> np.ndarray:
    """The notebook's AQI feature: the largest sub-index.

    As in ``calculate_aqi``: linear between breakpoints, 0 below and 500
    above them, unrounded; missing pollutants are skipped (NaN only when
    all six are missing).
    """
    levels = np.asarray(IAQI_LEVELS, dtype="float64")
    sub = np.full((len(table), len(POLLUTANTS)), np.nan)
    for j, pollutant in enumerate(POLLUTANTS):
        conc = table[pollutant].to_numpy(dtype="float64")
        if pollutant == "CO":
            conc = conc / 1000.0
        points = np.asarray(MODEL_AQI_BREAKPOINTS[pollutant], dtype="float64")
        sub[:, j] = np.interp(conc, points, levels, left=0.0, right=500.0)
    out = np.full(len(table), np.nan)
    some = ~np.isnan(sub).all(axis=1)
    out[some] = np.nanmax(sub[some], axis=1)
    return out


def relative_humidity(
    temp_c: np.ndarray, dewpoint_c: np.ndarray
) -> np.ndarray:
    """``calc_rh`` (build_base_features) in percent, clipped to 0-100.

    Magnus formula with the notebook's constants.
    """
    saturation = 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))
    actual = 6.112 * np.exp((17.67 * dewpoint_c) / (dewpoint_c + 243.5))
    rh: np.ndarray = np.clip(100.0 * (actual / saturation), 0.0, 100.0)
    return rh


def calendar_terms(time: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    """The nine calendar features of the hour ``time``.

    As in ``build_base_features``: Monday is day 0. The heating season
    is a day-of-year rule, so in a leap year it starts and ends a day
    earlier.
    """
    local = local_naive(time)
    hour = np.asarray(local.hour, dtype="float64")
    dow = np.asarray(local.day_of_week, dtype="float64")
    month = np.asarray(local.month, dtype="float64")
    doy = np.asarray(local.day_of_year)
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2 * np.pi * hour / 24.0),
            "dow_sin": np.sin(2 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * dow / 7.0),
            "month_sin": np.sin(2 * np.pi * month / 12.0),
            "month_cos": np.cos(2 * np.pi * month / 12.0),
            "is_weekend": (dow >= 5).astype("float64"),
            "is_rush_hour": np.isin(local.hour, sorted(RUSH_HOURS)).astype(
                "float64"
            ),
            "is_heating_season": (
                (doy >= HEATING_START_DOY) | (doy <= HEATING_END_DOY)
            ).astype("float64"),
        }
    )


def rain_washout(rain: pd.Series, station: pd.Series) -> pd.DataFrame:
    """``rain_ewma_12h`` and ``rain_ewma_24h`` (build_base_features).

    Per-station exponentially weighted means of hourly rain with
    half-lives of 6 and 12 h, over the rows in the order given.
    """
    grouped = rain.groupby(station.to_numpy(), sort=False)
    return pd.DataFrame(
        {
            "rain_ewma_12h": grouped.transform(
                lambda s: s.ewm(halflife=6, min_periods=1).mean()
            ),
            "rain_ewma_24h": grouped.transform(
                lambda s: s.ewm(halflife=12, min_periods=1).mean()
            ),
        }
    )


def wind_components(
    speed_ms: np.ndarray, direction_from_deg: np.ndarray
) -> tuple[Any, Any]:
    """``U`` (eastward) and ``V`` (northward) wind components.

    As in ``fill_wind``. The direction is where the wind blows FROM: a
    northerly wind has U = 0 and V < 0.
    """
    rad = np.radians(direction_from_deg)
    return -speed_ms * np.sin(rad), -speed_ms * np.cos(rad)


def _keyed(table: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """``table[columns]`` indexed by unique (station, Beijing hour)."""
    index = pd.MultiIndex.from_arrays(
        [table["station"].astype(str).to_numpy(), local_naive(table["time"])],
        names=["station", "time"],
    )
    if index.has_duplicates:
        raise ValueError("more than one row for a (station, hour) pair")
    return table[list(columns)].set_axis(index, axis=0)


def issue_features(history: pd.DataFrame) -> pd.DataFrame:
    """The 44 issue-time features of each row of ``history``.

    As in ``build_forecast_dataset``.

    Needs ``time``, ``station`` and the six pollutants in ug/m3; ``AQI``
    is computed if absent. Lags are looked up by clock time, so a
    missing hour gives NaN instead of shifting the series. Indexed by
    (station, Beijing wall-clock time).
    """
    table = history
    if AQI not in table.columns:
        table = table.assign(**{AQI: model_aqi(table)})
    base = _keyed(table, [*POLLUTANTS, AQI]).astype("float64")
    stations = base.index.get_level_values("station")
    times = pd.DatetimeIndex(base.index.get_level_values("time"))

    def earlier(hours: int) -> pd.DataFrame:
        index = pd.MultiIndex.from_arrays(
            [stations, times - pd.Timedelta(hours=hours)]
        )
        return base.reindex(index).set_axis(base.index, axis=0)

    columns: dict[str, np.ndarray] = {}
    lagged = {k: earlier(k) for k in sorted({*LAG_STEPS, 2})}
    for name in (*POLLUTANTS, AQI):
        columns[name] = base[name].to_numpy()
        for k in LAG_STEPS:
            columns[f"{name}_lag{k}"] = lagged[k][name].to_numpy()
    window = np.column_stack(
        [
            base[AQI].to_numpy(),
            lagged[1][AQI].to_numpy(),
            lagged[2][AQI].to_numpy(),
        ]
    )
    some = ~np.isnan(window).all(axis=1)
    roll_mean = np.full(len(base), np.nan)
    roll_max = np.full(len(base), np.nan)
    roll_mean[some] = np.nanmean(window[some], axis=1)
    roll_max[some] = np.nanmax(window[some], axis=1)
    columns["AQI_roll3_mean"] = roll_mean
    columns["AQI_roll3_max"] = roll_max
    return pd.DataFrame(columns, index=base.index)[list(ISSUE_FEATURES)]


def target_features(weather: pd.DataFrame) -> pd.DataFrame:
    """The 27 target-time features per ``weather`` row.

    As in ``build_base_features`` and ``build_forecast_dataset``.

    Needs ``time``, ``station`` and ``TARGET_INPUTS``, in time order per
    station and early enough for the rain averages. Derived columns
    already present are kept, so the notebook's table passes unchanged.
    """
    missing = [c for c in TARGET_INPUTS if c not in weather.columns]
    if missing:
        raise KeyError(f"target-time table lacks {missing}")
    table = _keyed(
        weather, [c for c in weather.columns if c not in ("time", "station")]
    )
    stations = table.index.get_level_values("station")
    times = pd.DatetimeIndex(table.index.get_level_values("time"))
    unknown = sorted(set(stations) - set(STATION_LATLON))
    if unknown:
        raise KeyError(f"unknown stations {unknown}")
    derived: dict[str, Any] = {
        "lat": stations.map(lambda s: STATION_LATLON[s][0]).to_numpy(
            dtype="float64"
        ),
        "lon": stations.map(lambda s: STATION_LATLON[s][1]).to_numpy(
            dtype="float64"
        ),
    }
    temp = table["TEMP"].to_numpy(dtype="float64")
    dewp = table["DEWP"].to_numpy(dtype="float64")
    derived["temp_dewp_spread"] = temp - dewp
    derived["calc_rh"] = relative_humidity(temp, dewp)
    if not {"rain_ewma_12h", "rain_ewma_24h"} <= set(table.columns):
        ordered = table["RAIN"].astype("float64").reset_index(drop=True)
        washout = rain_washout(ordered, pd.Series(stations))
        derived["rain_ewma_12h"] = washout["rain_ewma_12h"].to_numpy()
        derived["rain_ewma_24h"] = washout["rain_ewma_24h"].to_numpy()
    calendar = calendar_terms(times)
    for name in calendar.columns:
        derived[name] = calendar[name].to_numpy()
    derived["dispersion_index"] = table["era5_pbl"].to_numpy(
        dtype="float64"
    ) * (table["WSPM"].to_numpy(dtype="float64") + 0.5)
    out = table.copy()
    for name, values in derived.items():
        if name not in out.columns:
            out[name] = values
    return out[list(TARGET_FEATURES)].astype("float64")


def forecast_keys(
    stations: Iterable[str],
    issue_times: Iterable[pd.Timestamp],
    horizons: Iterable[int],
) -> pd.DataFrame:
    """Every (station, issue time, lead) key for ``design_matrix``."""
    horizons = [int(h) for h in horizons]
    bad = [h for h in horizons if h not in HORIZONS]
    if bad:
        raise ValueError(
            f"lead times must be between 1 and {MAX_HORIZON} h, got {bad}"
        )
    index = pd.MultiIndex.from_product(
        [
            list(stations),
            local_naive(pd.DatetimeIndex(list(issue_times))),
            horizons,
        ],
        names=["station", "issue_time", "horizon"],
    )
    return index.to_frame(index=False)


def design_matrix(
    issue: pd.DataFrame,
    target: pd.DataFrame,
    keys: pd.DataFrame,
    *,
    complete_target: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Model inputs for ``keys`` and the mask of servable rows.

    ``issue`` and ``target`` come from ``issue_features`` and
    ``target_features``; columns and dtypes follow training. A row is
    servable when its target hour exists and PM2.5 24 h before the issue
    time is known; other gaps stay NaN, as in training.
    ``complete_target=True`` also requires every target-time input,
    which training almost always had.
    """
    stations = keys["station"].astype(str).to_numpy()
    unknown = sorted(set(stations) - set(STATION_ID))
    if unknown:
        raise KeyError(f"unknown stations {unknown}")
    issue_time = local_naive(keys["issue_time"])
    horizon = keys["horizon"].to_numpy(dtype="int64")
    if len(horizon) and (horizon.min() < 1 or horizon.max() > MAX_HORIZON):
        raise ValueError(f"lead times must be between 1 and {MAX_HORIZON} h")
    target_time = issue_time + pd.to_timedelta(horizon, unit="h")
    left = issue.reindex(pd.MultiIndex.from_arrays([stations, issue_time]))
    target_index = pd.MultiIndex.from_arrays([stations, target_time])
    right = target.reindex(target_index)
    X = pd.DataFrame(
        np.column_stack(
            [
                left[list(ISSUE_FEATURES)].to_numpy(dtype="float32"),
                right[list(TARGET_FEATURES)].to_numpy(dtype="float32"),
            ]
        ),
        columns=[*ISSUE_FEATURES, *TARGET_FEATURES],
    )
    X["horizon"] = horizon.astype("int8")
    X["station_id"] = np.array([STATION_ID[s] for s in stations], dtype="int8")
    servable = target_index.isin(target.index) & ~np.isnan(
        X[REQUIRED_LAG].to_numpy()
    )
    if complete_target:
        servable &= ~np.isnan(X[list(TARGET_FEATURES)].to_numpy()).any(axis=1)
    return X[list(FEATURES)], np.asarray(servable, dtype=bool)
