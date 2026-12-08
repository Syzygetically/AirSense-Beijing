"""Forecasts for live mode from the stacked models.

The models are unchanged. Their pollutant inputs are the stations'
latest measurements, held over the hours before (the live source has no
hourly history), or the CAMS field when there are none; the weather is
a GFS forecast mapped onto ERA5, then onto the station instruments. The
dew point is recomputed from the mapped temperature and humidity.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from airsense.app.bias import QuantileMap, StationMap
from airsense.app.live import Snapshot
from airsense.config import DataSpec, Settings
from airsense.stack.archive import DEFAULT_LEADS, forecast_for_keys
from airsense.stack.bundle import StackForecaster, StackLock
from airsense.stack.contract import (
    HORIZONS,
    MAX_HORIZON,
    POLLUTANTS,
    forecast_keys,
    issue_features,
    rain_washout,
    target_features,
    wind_components,
)

log = logging.getLogger(__name__)

CARD_LEADS: tuple[int, ...] = (1, 6, 12, 24)
CITY_VARIABLES: dict[str, str] = {
    "boundary_layer_height": "era5_pbl",
    "direct_radiation": "era5_radiation",
    "relative_humidity_2m": "era5_rh",
    "cloud_cover": "era5_cloud",
}
CAMS_NOTE = (
    "pollutant history is the CAMS model field (about 45 km), not station "
    "measurements; neighbouring stations share a grid cell and start from "
    "the same values"
)
MEASURED_NOTE = (
    "pollutant history is each station's latest measurement, held over "
    "the 24 h before because the live source has no hourly history; a "
    "station without a recent measurement gets no forecast"
)


def dew_point(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Dew point (C) from temperature (C) and relative humidity (%).

    The inverse of the contract's ``relative_humidity`` (same Magnus
    constants). Humidity is clipped to 1-100 %; NaN stays NaN.
    """
    gamma = np.log(np.clip(rh_pct, 1.0, 100.0) / 100.0) + 17.67 * temp_c / (
        temp_c + 243.5
    )
    out: np.ndarray = 243.5 * gamma / (17.67 - gamma)
    return out


def station_inputs(site: pd.DataFrame) -> pd.DataFrame:
    """The models' station weather from Open-Meteo columns.

    ``site`` is already mapped onto the station instruments. The map
    moves only temperature, so the dew point is capped at it.
    """
    speed = site["wind_speed_10m"].to_numpy(dtype="float64")
    u, v = wind_components(
        speed, site["wind_direction_10m"].to_numpy(dtype="float64")
    )
    temperature = site["temperature_2m"].to_numpy(dtype="float64")
    dewp = np.minimum(
        site["dew_point_2m"].to_numpy(dtype="float64"), temperature
    )
    return pd.DataFrame(
        {
            "time": site["time"].reset_index(drop=True),
            "station": site["station"].astype(str).reset_index(drop=True),
            "TEMP": temperature,
            "PRES": site["surface_pressure"].to_numpy(dtype="float64"),
            "DEWP": dewp,
            "RAIN": site["precipitation"].to_numpy(dtype="float64"),
            "U": u,
            "V": v,
            "WSPM": speed,
        }
    )


def _stat(skill: dict[str, Any], *path: str | int) -> float | None:
    node: Any = skill
    for key in path:
        if not isinstance(node, dict) or str(key) not in node:
            return None
        node = node[str(key)]
    return float(node) if isinstance(node, int | float) else None


def _fmt(value: float | None, decimals: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{decimals}f}"


@dataclass
class ModelCard:
    """What the chatbot and the API say about the forecaster."""

    version: str
    skill: dict[str, Any]
    bias_corrected: bool
    station_mapped: bool

    def mae(self, pollutant: str, lead: int | str) -> float | None:
        return _stat(self.skill, "pollutants", pollutant, lead, "mae")

    def persistence_mae(self, pollutant: str, lead: int | str) -> float | None:
        return _stat(
            self.skill, "pollutants", pollutant, lead, "persistence_mae"
        )

    def mae_by_lead(
        self, pollutant: str, leads: tuple[int, ...] = CARD_LEADS
    ) -> dict[str, Any]:
        return {str(lead): self.mae(pollutant, lead) for lead in leads}

    def text(self) -> str:
        """Stable system prompt text (no timestamps: it is cached)."""
        leads = " / ".join(f"{lead} h" for lead in CARD_LEADS)
        rows = []
        for pollutant in POLLUTANTS:
            cells = [
                f"{_fmt(self.mae(pollutant, lead))} "
                f"({_fmt(self.persistence_mae(pollutant, lead))})"
                for lead in CARD_LEADS
            ]
            rows.append(f"{pollutant} " + " / ".join(cells))
        aqi = [
            _fmt(_stat(self.skill, "aqi", "app", lead, "mae"))
            for lead in CARD_LEADS
        ]
        exact = _stat(self.skill, "aqi", "app", 24, "category_exact")
        near = _stat(self.skill, "aqi", "app", 24, "category_within_one")
        recall = [
            _stat(self.skill, "pm25_heavy", lead, "recall") for lead in (1, 24)
        ]
        weather = "a GFS forecast" + (
            " mapped onto the ERA5 distribution"
            if self.bias_corrected
            else " (not bias-corrected)"
        )
        if self.station_mapped:
            weather += (
                " and, for temperature, pressure and wind speed, onto each"
                " station's own"
            )
            weather += " instruments"
        lines = [
            f"Forecast model {self.version}: the project team's stacked "
            "model. For each of PM2.5, PM10, SO2, NO2, CO and O3 it blends a "
            "HistGradientBoosting, an XGBoost and a CatBoost regressor with "
            "a non-negative ridge and forecasts the hourly concentration "
            f"(ug/m3) at each of the 12 stations 1 to {MAX_HORIZON} hours "
            "ahead. Inputs: the six pollutants at the issue time and 1, 3, "
            "6, 12 and 24 h earlier; and for the target hour the station "
            "weather (temperature, pressure, dew point, rain, wind), "
            "boundary-layer height, radiation, humidity, cloud cover and "
            "calendar terms.",
            "Trained on March 2013 - February 2016; early stopping and the "
            "blend used March - August 2016; tested on September 2016 - "
            "February 2017 against genuine sensor readings, using the "
            "weather that was later observed at the target hour (the same "
            "half-year was also used to compare feature sets, so the test "
            "errors are slightly optimistic).",
            f"Test mean absolute error in ug/m3 at lead times {leads}, with "
            "the error of persistence (the value at the issue time carried "
            "forward) in brackets: " + "; ".join(rows) + ".",
            "Hourly AQI (HJ 633-2026) from the six forecasts: MAE "
            f"{' / '.join(aqi)} at those lead times; at 24 h the category is "
            f"right in {_fmt(exact and exact * 100, 0)} % of hours and within "
            f"one category in {_fmt(near and near * 100, 0)} %. Hours with "
            "PM2.5 above 150 ug/m3 are caught in "
            f"{_fmt(recall[0] and recall[0] * 100, 0)} % of cases at 1 h and "
            f"{_fmt(recall[1] and recall[1] * 100, 0)} % at 24 h.",
            "The six pollutants are forecast independently and negative "
            "values are cut to 0: a forecast of exactly 0 means very low, "
            "not zero (about 6 % of the PM2.5 test forecasts were 0 while no "
            "reading was below 2), and PM10 can come out below PM2.5. Hours "
            "above 150 ug/m3 PM2.5 are under-forecast on average.",
            "In live use (the explorer's Live mode and this chat) the inputs "
            "are not the ones it was trained on: the forecast starts from "
            "each station's latest measurement, held over the 24 h before, "
            "or, where there are no measurements, from the CAMS model field "
            "(about 45 km); the data of each answer say which. The weather "
            f"at the target hour is {weather}. Expect errors above the test "
            "errors, and say so.",
        ]
        return " ".join(lines)


@dataclass
class LiveForecast:
    """Forecasts issued now for 24 h, and issued earlier for now."""

    now: pd.Timestamp
    issued: pd.DataFrame
    """``time`` (target hour), ``station``, ``horizon`` and the six
    pollutants; 12 x 24 rows."""
    valid_now: dict[int, pd.DataFrame]
    """Lead time -> forecasts valid at ``now`` issued that many hours
    ago, indexed by station."""
    notes: dict[str, Any] = field(default_factory=dict)

    def at_now(self, lead: int) -> dict[str, float]:
        """PM2.5 per station, forecast ``lead`` hours ago for now."""
        frame = self.valid_now.get(lead)
        if frame is None:
            return {}
        return {str(s): float(v) for s, v in frame["PM2.5"].items()}

    def until(self, hours: int) -> pd.DataFrame:
        return self.issued[self.issued["horizon"] <= hours]


class LiveForecaster:
    def __init__(
        self,
        stack: StackForecaster,
        spec: DataSpec,
        *,
        qmap: QuantileMap | None = None,
        station_map: StationMap | None = None,
        skill: dict[str, Any] | None = None,
    ) -> None:
        self.stack = stack
        self.spec = spec
        self.qmap = qmap
        self.station_map = station_map
        self.skill = (
            skill
            if skill is not None
            else (stack.lock.skill if stack.lock else {})
        )
        self.leads = DEFAULT_LEADS
        self._lock = threading.Lock()
        self._cached: tuple[tuple[str, str], LiveForecast] | None = None

    @classmethod
    def load(
        cls,
        settings: Settings,
        spec: DataSpec,
        *,
        qmap: QuantileMap | None = None,
        station_map: StationMap | None = None,
    ) -> LiveForecaster:
        """Load the lock's model files or raise ``StackUnavailable``."""
        lock = StackLock.read(settings.stack_lock_path)
        stack = StackForecaster.load(settings.stack_path, lock)
        return cls(stack, spec, qmap=qmap, station_map=station_map)

    @property
    def version(self) -> str:
        return self.stack.version

    def corrected_weather(self, weather: pd.DataFrame) -> pd.DataFrame:
        """Weather sorted by station and time, mapped onto ERA5.

        The dew point is recomputed from the mapped temperature and
        humidity instead of being mapped on its own.
        """
        table = weather.sort_values(
            ["station", "time"], kind="mergesort"
        ).reset_index(drop=True)
        table["station"] = pd.Categorical(
            table["station"].astype(str), categories=self.spec.stations
        )
        out = self.qmap.apply(table) if self.qmap is not None else table
        if "relative_humidity_2m" in out.columns:
            out["dew_point_2m"] = dew_point(
                out["temperature_2m"].to_numpy(dtype="float64"),
                out["relative_humidity_2m"].to_numpy(dtype="float64"),
            )
        return out

    def _city_inputs(
        self, snapshot: Snapshot, weather: pd.DataFrame
    ) -> tuple[pd.DataFrame, str]:
        names = list(CITY_VARIABLES)
        if snapshot.city_weather is not None:
            city = snapshot.city_weather
            city = self.qmap.apply(city) if self.qmap is not None else city
            source = (
                "forecast at the ERA5 grid point of the training data "
                "(40.0 N, 116.5 E)"
            )
        else:
            city = (
                weather.groupby("time", observed=True)[names]
                .mean()
                .reset_index()
            )
            source = (
                "mean of the forecast at the 12 station points "
                "(capture without city point)"
            )
        return city[["time", *names]].rename(columns=CITY_VARIABLES), source

    def target_table(
        self, snapshot: Snapshot
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Target-hour inputs of the snapshot and their sources."""
        weather = self.corrected_weather(snapshot.weather)
        site = (
            self.station_map.apply(weather)
            if self.station_map is not None
            else weather
        )
        table = station_inputs(site)
        city, city_source = self._city_inputs(snapshot, weather)
        table = table.merge(
            city, on="time", how="left", validate="many_to_one"
        )
        washout, rain_days = self._rain_averages(table, snapshot)
        table = table.merge(
            washout, on=["time", "station"], how="left", validate="one_to_one"
        )
        notes = {
            "pollutant_history": CAMS_NOTE,
            "weather": f"{snapshot.raw.forecast_model} forecast"
            + (
                ", mapped onto ERA5"
                if self.qmap is not None
                else ", not bias-corrected"
            )
            + (
                " and onto the station instruments"
                if self.station_map is not None
                else ""
            ),
            "city_inputs": city_source,
            "rain_history_days": rain_days,
        }
        return table, notes

    def _rain_averages(
        self, table: pd.DataFrame, snapshot: Snapshot
    ) -> tuple[pd.DataFrame, float]:
        """``rain_ewma_12h`` and ``rain_ewma_24h`` per (time, station)
        of ``table``, and the days of precipitation behind them. The
        long history is put in front of the forecast table."""
        recent = table[["time", "station", "RAIN"]]
        series = recent
        if snapshot.rain_history is not None:
            older = snapshot.rain_history.rename(
                columns={"precipitation": "RAIN"}
            )
            older = older.assign(station=older["station"].astype(str))
            first = recent.groupby("station")["time"].min()
            last = older.groupby("station")["time"].max().reindex(first.index)
            if (last >= first - pd.Timedelta(hours=1)).all():
                older = older[older["time"] < older["station"].map(first)]
                series = pd.concat(
                    [older[["time", "station", "RAIN"]], recent],
                    ignore_index=True,
                )
            # the history ends before the weather table starts: hours
            # would be missing
            else:
                log.warning(
                    "rain history does not reach the weather table; not used"
                )
        series = series.sort_values(
            ["station", "time"], kind="mergesort"
        ).reset_index(drop=True)
        averages = rain_washout(
            series["RAIN"].astype("float64"), series["station"]
        )
        out = pd.concat([series[["time", "station"]], averages], axis=1)
        span = (snapshot.now - series["time"].min()) / pd.Timedelta(days=1)
        return out, round(float(span), 1)

    def history_table(self, snapshot: Snapshot) -> pd.DataFrame:
        """The six pollutants (ug/m3) per station up to ``now``.

        With measurements, each measured station's reading over every
        hour (a pollutant it does not report stays empty, like the gaps
        in training) and nothing for the other stations; else the CAMS
        field.
        """
        rows = snapshot.air_quality[
            snapshot.air_quality["time"] <= snapshot.now
        ]
        table = rows[["time", *POLLUTANTS]].astype(
            dict.fromkeys(POLLUTANTS, "float64")
        )
        table.insert(1, "station", rows["station"].astype(str))
        table = table.reset_index(drop=True)
        if snapshot.measured is None:
            return table
        readings = snapshot.measured.set_index("station")[list(POLLUTANTS)]
        table[list(POLLUTANTS)] = readings.reindex(table["station"]).to_numpy(
            dtype="float64"
        )
        return table

    def forecast(self, snapshot: Snapshot) -> LiveForecast:
        """Forecasts for a snapshot, kept until the snapshot changes."""
        key = (snapshot.raw.fetched_at, snapshot.now.isoformat())
        with self._lock:
            if self._cached is not None and self._cached[0] == key:
                return self._cached[1]
            history = self.history_table(snapshot)
            issue = issue_features(history)
            table, notes = self.target_table(snapshot)
            target = target_features(table)
            now = snapshot.now
            stations = list(self.spec.stations)
            issued = forecast_for_keys(
                self.stack,
                issue,
                target,
                forecast_keys(stations, [now], HORIZONS),
                complete_target=True,
                threads=1,
            )
            # forecasts issued hours ago for now: from a held reading
            # they would only repeat it, so none with measurements
            valid_now: dict[int, pd.DataFrame] = {}
            leads = self.leads if snapshot.measured is None else ()
            for lead in leads:
                keys = forecast_keys(
                    stations, [now - pd.Timedelta(hours=lead)], [lead]
                )
                frame = forecast_for_keys(
                    self.stack,
                    issue,
                    target,
                    keys,
                    complete_target=True,
                    threads=1,
                )
                valid_now[lead] = frame.set_index("station")[list(POLLUTANTS)]
            if snapshot.measured is not None:
                notes["pollutant_history"] = MEASURED_NOTE
            first = history["time"].min()
            notes["history_hours"] = (
                int((now - first) / pd.Timedelta(hours=1))
                if len(history)
                else 0
            )
            missing = int(
                np.isnan(issued[list(POLLUTANTS)].to_numpy()).all(axis=1).sum()
            )
            if missing:
                notes["rows_without_forecast"] = missing
            result = LiveForecast(
                now=now, issued=issued, valid_now=valid_now, notes=notes
            )
            self._cached = (key, result)
            return result

    def card(self) -> ModelCard:
        return ModelCard(
            version=self.version,
            skill=self.skill,
            bias_corrected=self.qmap is not None,
            station_mapped=self.station_map is not None,
        )
