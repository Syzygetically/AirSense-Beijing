"""The ``mock`` backend answers from the tools alone, without a key."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel

from airsense.app.forecast import CAMS_NOTE, LiveForecaster
from airsense.app.history import HistoricalContext
from airsense.app.live import LiveUnavailable, Snapshot, SnapshotSource
from airsense.app.schemas import POLLUTANT_KEYS
from airsense.app.today import _num, air_quality_entries, air_quality_summary
from airsense.config import DataSpec, Settings
from airsense.features.aqi import category
from airsense.features.wind import COMPASS_POINTS, DEFAULT_CALM_THRESHOLD_MS
from airsense.stack.contract import MAX_HORIZON

log = logging.getLogger(__name__)

ChatEvent = tuple[str, Any]
FALLBACK_BETA = "server-side-fallback-2026-07-01"
QUESTION_MAX_CHARS = 1000
HISTORY_MAX_TURNS = 10


class AppPrompt(BaseModel):
    system_prompt: str
    pricing_usd_per_mtok: dict[str, dict[str, float]]


@lru_cache(maxsize=2)
def load_app_prompt(path: Path) -> AppPrompt:
    with open(path, encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    return AppPrompt.model_validate(raw)


def estimate_cost(
    usage: dict[str, int], model: str, pricing: dict[str, dict[str, float]]
) -> float | None:
    """USD for one question from the summed usage; None when the model
    is not in the price table."""
    key = next(
        (
            k
            for k in sorted(pricing, key=len, reverse=True)
            if model.startswith(k)
        ),
        None,
    )
    if key is None:
        return None
    p = pricing[key]
    cost = (
        usage.get("input_tokens", 0) * p["input"]
        + usage.get("output_tokens", 0) * p["output"]
        + usage.get("cache_read_input_tokens", 0) * p["cache_read"]
        + usage.get("cache_creation_input_tokens", 0) * p["cache_write"]
    ) / 1e6
    return round(cost, 6)


def _compact(obj: Any) -> str:
    def default(o: Any) -> Any:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, pd.Timestamp | dt.datetime | dt.date):
            return o.isoformat()
        return str(o)

    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), default=default
    )


def compass(direction_deg: float) -> str:
    return COMPASS_POINTS[int(((direction_deg + 11.25) % 360) // 22.5)]


@dataclass
class ToolContext:
    snapshot: Snapshot
    spec: DataSpec
    forecaster: LiveForecaster | None
    history: HistoricalContext | None
    aliases: dict[str, str] = field(default_factory=dict)
    data_used: list[dict[str, Any]] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def now_text(self) -> str:
        return self.snapshot.now.strftime("%Y-%m-%d %H:%M (+08:00)")

    def resolve_station(self, name: str) -> str:
        key = name.strip().lower()
        for station in self.spec.stations:
            if station.lower() == key:
                return station
        if key in self.aliases:
            return self.aliases[key]
        raise ValueError(
            f"unknown station {name!r}; valid names: "
            f"{', '.join(self.spec.stations)}"
        )

    def resolve_pollutant(self, name: str) -> str:
        key = (
            name.strip()
            .upper()
            .replace("PM2_5", "PM2.5")
            .replace("PM25", "PM2.5")
        )
        if key not in self.spec.pollutants:
            raise ValueError(
                f"unknown pollutant {name!r}; use one of "
                f"{self.spec.pollutants}"
            )
        return key

    def used(self, source: str, when: str | None = None) -> None:
        entry = {"source": source, "time": when or self.now_text}
        if entry not in self.data_used:
            self.data_used.append(entry)


CAMS_SOURCE = (
    "CAMS model field via Open-Meteo (about 45 km resolution, not a station "
    "measurement)"
)
MEASURED_SOURCE = (
    "station measurements (Beijing Municipal Environmental Monitoring "
    "Center via aqicn.org, converted from the US AQI; up to 3 h old)"
)
GFS_SOURCE = (
    "GFS forecast via Open-Meteo (bias-corrected to ERA5 where mapped)"
)
STACK_SOURCE = (
    "stacked forecast model of the project (starting from the current "
    "pollutant values and GFS weather)"
)
RECORD_SOURCE = (
    "2013-2017 station record (UCI Beijing Multi-Site Air-Quality Data)"
)


def _current_summary(ctx: ToolContext) -> dict[str, dict[str, Any]]:
    return air_quality_summary(ctx.snapshot.current_rows(), ctx.spec)


def _current_source(ctx: ToolContext) -> str:
    """Where the current values come from: measurements, else CAMS."""
    return CAMS_SOURCE if ctx.snapshot.measured is None else MEASURED_SOURCE


def build_tools(ctx: ToolContext) -> list[Any]:
    """The six read-only tools, bound to one snapshot."""
    from anthropic import beta_tool
    from anthropic.lib.tools import ToolError

    def record(name: str, args: dict[str, Any]) -> None:
        ctx.calls.append({"tool": name, "input": args})

    @beta_tool(eager_input_streaming=True)
    def get_station_now(station: str) -> str:
        """Latest air quality at one station: PM2.5, PM10, SO2, NO2, CO,
        O3 (ug/m3), hourly AQI and category under HJ 633-2026, measured
        at the station (the CAMS model field where there are no
        measurements; the result's source says which). Without
        measurements it adds what the forecast model gives for this
        same hour when started from the values of 3 h and 24 h ago.
        Call it for any question about the current situation at a
        named station.

        Args:
            station: Station name , one of Aotizhongxin, Changping, Dingling, Dongsi,
                Guanyuan, Gucheng, Huairou, Nongzhanguan, Shunyi,
                Tiantan, Wanliu, Wanshouxigong.
        """
        record("get_station_now", {"station": station})
        try:
            name = ctx.resolve_station(station)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        entry = _current_summary(ctx)[name]
        source = _current_source(ctx)
        ctx.used(source)
        out: dict[str, Any] = {
            "station": name,
            "time": ctx.now_text,
            "source": source,
            "values_ugm3": {k: entry[k] for k in POLLUTANT_KEYS.values()},
            "aqi": entry["aqi"],
            "category": f"{entry['cat_zh']} ({entry['cat_en']})"
            if entry["cat"]
            else None,
            "primary_pollutant": entry["primary"],
        }
        if ctx.snapshot.measured is not None:
            read = ctx.snapshot.measured.set_index("station")["time"]
            when = read.get(name)
            out["measured_at"] = (
                None if when is None else when.strftime("%Y-%m-%d %H:%M")
            )
            out["note"] = (
                "the station's latest hourly reading"
                if when is not None
                else "no recent measurement at this station"
            )
            return _compact(out)
        earlier: dict[str, float | None] | None = None
        if ctx.forecaster is not None:
            live = ctx.forecaster.forecast(ctx.snapshot)
            earlier = {
                f"from_values_{lead}h_ago": _num(
                    live.at_now(lead).get(name), 1
                )
                for lead in ctx.forecaster.leads
            }
            ctx.used(STACK_SOURCE)
        out["model_pm25_for_this_hour"] = earlier
        out["model_note"] = (
            "model values for the current hour, started from the values of "
            "that many hours ago and the weather now given for this hour; a "
            "check of the model against the CAMS value, not a stored forecast"
        )
        out["note"] = (
            "values are a model field; stations in the same CAMS grid cell "
            "show equal numbers"
        )
        return _compact(out)

    @beta_tool(eager_input_streaming=True)
    def get_city_ranking(pollutant: str = "PM2.5") -> str:
        """Current values at all 12 stations ranked from worst to best,
        with hourly AQI and category, plus the city median, mean,
        minimum and maximum. Call it for city-wide questions: overall
        air quality now, the worst or cleanest stations, how many
        stations are in a category.

        Args:
            pollutant: One of PM2.5, PM10, SO2, NO2, CO, O3 (default
                PM2.5).
        """
        record("get_city_ranking", {"pollutant": pollutant})
        try:
            key = ctx.resolve_pollutant(pollutant)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        summary = _current_summary(ctx)
        col = POLLUTANT_KEYS[key]
        ranked = sorted(
            (
                {
                    "station": name,
                    f"{key}_ugm3": e[col],
                    "aqi": e["aqi"],
                    "category": f"{e['cat_zh']} ({e['cat_en']})"
                    if e["cat"]
                    else None,
                    "primary_pollutant": e["primary"],
                }
                for name, e in summary.items()
            ),
            key=lambda r: (r[f"{key}_ugm3"] is None, -(r[f"{key}_ugm3"] or 0)),
        )
        values = np.array(
            [r[f"{key}_ugm3"] for r in ranked if r[f"{key}_ugm3"] is not None]
        )
        source = _current_source(ctx)
        ctx.used(source)
        return _compact(
            {
                "time": ctx.now_text,
                "source": source,
                "pollutant": key,
                "ranking_worst_first": ranked,
                "city": {
                    "median": _num(np.median(values), 1)
                    if len(values)
                    else None,
                    "mean": _num(values.mean(), 1) if len(values) else None,
                    "min": _num(values.min(), 1) if len(values) else None,
                    "max": _num(values.max(), 1) if len(values) else None,
                    "n_stations": len(values),
                },
                "aqi_standard": "HJ 633-2026, hourly values with the 24-h PM "
                "breakpoints",
            }
        )

    @beta_tool(eager_input_streaming=True)
    def get_wind_now(station: str | None = None) -> str:
        """Current wind at one station or at all stations: speed (m/s)
        and the direction the wind blows FROM at 10 m and 100 m, the
        compass point, where it is blowing towards, and whether it is
        calm (below 0.5 m/s). From the GFS forecast for the current
        hour. Call it for questions about wind, dispersion, or where
        pollution is coming from or going to.

        Args:
            station: Station name, or omit for all stations and the city
                summary.
        """
        record("get_wind_now", {"station": station})
        weather = (
            ctx.forecaster.corrected_weather(ctx.snapshot.weather)
            if ctx.forecaster is not None
            else ctx.snapshot.weather
        )
        rows = weather[weather["time"] == ctx.snapshot.now]
        if station is not None:
            try:
                name = ctx.resolve_station(station)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            rows = rows[rows["station"].astype(str) == name]
        items = []
        for _, r in rows.iterrows():
            speed = _num(r["wind_speed_10m"], 1)
            direction = _num(r["wind_direction_10m"], 0)
            calm = speed is not None and speed < DEFAULT_CALM_THRESHOLD_MS
            items.append(
                {
                    "station": str(r["station"]),
                    "speed_10m_ms": speed,
                    "from_direction_deg": direction,
                    "from_compass": None
                    if calm or direction is None
                    else compass(direction),
                    "blowing_towards": None
                    if calm or direction is None
                    else compass((direction + 180) % 360),
                    "calm": calm,
                    "speed_100m_ms": _num(r["wind_speed_100m"], 1),
                    "boundary_layer_height_m": _num(
                        r["boundary_layer_height"], 0
                    ),
                }
            )
        ctx.used(GFS_SOURCE)
        out: dict[str, Any] = {
            "time": ctx.now_text,
            "source": GFS_SOURCE,
            "stations": items,
        }
        if station is None and items:
            speeds = np.array(
                [
                    i["speed_10m_ms"]
                    for i in items
                    if i["speed_10m_ms"] is not None
                ]
            )
            rad = np.deg2rad(
                np.array(
                    [
                        i["from_direction_deg"]
                        for i in items
                        if i["from_direction_deg"] is not None
                    ]
                )
            )
            mean_dir = (
                np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean()))
                + 360
            ) % 360
            out["city"] = {
                "mean_speed_10m_ms": _num(speeds.mean(), 1)
                if len(speeds)
                else None,
                "mean_from_direction_deg": _num(mean_dir, 0),
                "mean_from_compass": compass(float(mean_dir)),
                "calm_stations": int(sum(1 for i in items if i["calm"])),
                "dispersion_note": "low wind and a shallow boundary layer "
                "trap pollution near the ground",
            }
        return _compact(out)

    @beta_tool(eager_input_streaming=True)
    def get_historical_context(
        station: str | None = None, window_days: int = 7
    ) -> str:
        """How the current PM2.5 compares with the 2013-2017 record for
        the same calendar window (same day of year +/- window_days, all
        four years): percentiles of the hourly record and the percentile
        rank of the current value. Call it for "is this normal",
        "compared with past years", or "typical for this time of year"
        questions.

        Args:
            station: Station name, or omit for the city median.
            window_days: Half-width of the calendar window in days
                (1-30, default 7).
        """
        record(
            "get_historical_context",
            {"station": station, "window_days": window_days},
        )
        if ctx.history is None:
            raise ToolError(
                "the 2013-2017 record is not loaded in this deployment"
            )
        window = max(1, min(int(window_days), 30))
        name = None
        if station is not None:
            try:
                name = ctx.resolve_station(station)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
        summary = _current_summary(ctx)
        if name is not None:
            current = summary[name]["pm25"]
        else:
            vals = [
                e["pm25"] for e in summary.values() if e["pm25"] is not None
            ]
            current = _num(np.median(vals), 1) if vals else None
        stats = ctx.history.window_percentiles(
            ctx.snapshot.now.date(), station=name, window_days=window
        )
        rank = (
            ctx.history.percentile_of(
                current,
                ctx.snapshot.now.date(),
                station=name,
                window_days=window,
            )
            if current is not None
            else None
        )
        source = _current_source(ctx)
        ctx.used(source)
        ctx.used(RECORD_SOURCE, "Mar 2013 - Feb 2017")
        return _compact(
            {
                "time": ctx.now_text,
                "current_pm25_ugm3": current,
                "current_source": source,
                "record": stats,
                "percentile_rank_of_current_value": rank,
                "record_source": RECORD_SOURCE,
                "note": "the record ends in February 2017; percentiles are "
                "over hourly values",
            }
        )

    @beta_tool(eager_input_streaming=True)
    def get_model_forecast(
        station: str | None = None, hours: int = 24, pollutant: str = "PM2.5"
    ) -> str:
        """Forecast for the next hours from the project's stacked model,
        started now. The model reaches 24 hours at most, so "tomorrow"
        is covered only up to this time tomorrow. Returns one row per
        hour with the lead time, the forecast of one pollutant (ug/m3),
        the model's test error at that lead time and the test error of
        simply keeping the current value (persistence); the hourly AQI
        with its HJ 633-2026 category from all six forecast pollutants;
        and the CAMS forecast of the same pollutant for comparison. Call
        it for "tonight", "the next hours", "tomorrow morning" or any
        question about how the air will evolve.

        Args:
            station: Station name, or omit for the city (all 12
                stations).
            hours: Hours after now to cover (1-24, default 24).
            pollutant: One of PM2.5, PM10, SO2, NO2, CO, O3 (default
                PM2.5).
        """
        record(
            "get_model_forecast",
            {"station": station, "hours": hours, "pollutant": pollutant},
        )
        if ctx.forecaster is None:
            raise ToolError(
                "the forecast model is not loaded in this deployment"
            )
        requested = int(hours)
        horizon = max(1, min(requested, MAX_HORIZON))
        name = None
        try:
            key = ctx.resolve_pollutant(pollutant)
            if station is not None:
                name = ctx.resolve_station(station)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        now = ctx.snapshot.now
        end = now + pd.Timedelta(hours=horizon)
        rows = (
            ctx.forecaster.forecast(ctx.snapshot)
            .until(horizon)
            .reset_index(drop=True)
        )
        cams = ctx.snapshot.air_quality
        cams = cams[(cams["time"] > now) & (cams["time"] <= end)]
        if name is not None:
            rows = rows[rows["station"] == name].reset_index(drop=True)
            cams = cams[cams["station"].astype(str) == name]
        # the AQI is taken per station first: the AQI of averaged
        # concentrations would sit below what most stations are forecast
        per_station = air_quality_entries(rows, ctx.spec)
        rows = rows.assign(
            aqi=[
                np.nan if q["aqi"] is None else float(q["aqi"])
                for q in per_station
            ],
            primary=[q["primary"] for q in per_station],
        )
        card = ctx.forecaster.card()
        stamp = "%d %H:%M"
        forecast_rows: list[list[Any]] = []
        aqi_rows: list[list[Any]] = []
        worst: dict[str, Any] | None = None
        for _, group in rows.groupby("time", sort=True):
            when = pd.Timestamp(group["time"].iloc[0])
            lead = int(group["horizon"].iloc[0])
            value = group[key].mean()
            forecast_rows.append(
                [
                    when.strftime(stamp),
                    lead,
                    _num(value, 1),
                    _num(card.mae(key, lead), 1),
                    _num(card.persistence_mae(key, lead), 1),
                ]
            )
            known = group.dropna(subset=["aqi"])
            if known.empty:
                continue
            top = known.iloc[int(np.argmax(known["aqi"].to_numpy()))]
            level = float(known["aqi"].median())
            cat = category([level])
            label = f"{cat['zh'][0]} ({cat['en'][0]})"
            entry = {
                "time": when.strftime("%Y-%m-%d %H:%M"),
                "aqi": round(level),
                "category": label,
            }
            if name is None:
                aqi_rows.append(
                    [
                        when.strftime(stamp),
                        round(level),
                        label,
                        int(top["aqi"]),
                        top["station"],
                    ]
                )
                entry["highest_station"] = (
                    f"{top['station']} (AQI {int(top['aqi'])})"
                )
            else:
                aqi_rows.append([when.strftime(stamp), round(level), label])
                entry["primary_pollutant"] = top["primary"]
            if worst is None or entry["aqi"] > worst["aqi"]:
                worst = entry
        values = np.array(
            [r[2] if r[2] is not None else np.nan for r in forecast_rows]
        )
        has_value = ~np.isnan(values)
        cams_series = cams.groupby("time", observed=True)[key].mean()
        cams_times = pd.DatetimeIndex(cams_series.index)
        # with measurements, stations without a recent one have no
        # forecast: the city figures cover the others
        n_city = int(rows.dropna(subset=[key])["station"].nunique())
        measured = ctx.snapshot.measured is not None
        start = (
            "each station's latest measurement, held over the 24 h before "
            "(stations without a recent one have no forecast)"
            if measured
            else "the CAMS field"
        )
        ctx.used(STACK_SOURCE)
        ctx.used(GFS_SOURCE)
        ctx.used(_current_source(ctx))
        ctx.used(CAMS_SOURCE)
        out: dict[str, Any] = {
            "scope": name or f"city: the {n_city} stations",
            "issued_at": ctx.now_text,
            "horizon_hours": horizon,
            "covers_until": end.strftime("%Y-%m-%d %H:%M"),
            "pollutant": key,
            "model": card.version,
            "forecast_columns": [
                "time",
                "lead_h",
                f"{key} forecast ug/m3"
                + ("" if name else f" (mean of the {n_city} stations)"),
                "test MAE at this lead",
                "test MAE of persistence at this lead",
            ],
            "forecast_hourly": forecast_rows,
            "forecast_summary": {
                "mean": _num(np.nanmean(values), 1)
                if has_value.any()
                else None,
                "min": _num(np.nanmin(values), 1) if has_value.any() else None,
                "max": _num(np.nanmax(values), 1) if has_value.any() else None,
                "peak_at": forecast_rows[int(np.nanargmax(values))][0]
                if has_value.any()
                else None,
            },
            "aqi_columns": ["time", "AQI", "category"]
            if name
            else [
                "time",
                "median AQI of the stations",
                "its category",
                "highest AQI",
                "at",
            ],
            "aqi_hourly": aqi_rows,
            "aqi_basis": "HJ 633-2026 hourly AQI of each station from its "
            "six forecast pollutants",
            "worst_hour": worst,
            "cams_forecast_hourly_ugm3": [
                [t.strftime(stamp), _num(v, 1)]
                for t, v in zip(
                    cams_times,
                    cams_series.to_numpy(dtype="float64"),
                    strict=True,
                )
            ],
            "uncertainty": {
                "note": "the test errors (September 2016 - February 2017) "
                "were measured from station measurements and the weather "
                f"later observed; this forecast starts from {start} and a "
                "GFS weather forecast, so expect larger errors. Where the "
                "persistence error on a row is smaller than the model's, "
                "the current value is the better guide for that hour."
                + ("" if measured else " " + CAMS_NOTE),
            },
            "sources": list(
                dict.fromkeys(
                    [
                        STACK_SOURCE,
                        GFS_SOURCE,
                        _current_source(ctx),
                        CAMS_SOURCE,
                    ]
                )
            ),
        }
        if requested > MAX_HORIZON:
            out["limit_note"] = (
                f"{requested} h were asked for; the model reaches "
                f"{MAX_HORIZON} h, so nothing is returned after "
                f"{out['covers_until']}"
            )
        return _compact(out)

    @beta_tool(eager_input_streaming=True)
    def get_historical_day(date: str, station: str | None = None) -> str:
        """Daily summary of one date of the 2013-2017 station record
        (1 March 2013 to 28 February 2017): daily mean and hourly
        maximum PM2.5, the daily AQI from 24-h averages, category and
        primary pollutant per station, and the city mean. Call it for
        questions about a specific past date or episode in that period.

        Args:
            date: Calendar date as YYYY-MM-DD.
            station: Station name, or omit for all stations.
        """
        record("get_historical_day", {"date": date, "station": station})
        if ctx.history is None:
            raise ToolError(
                "the 2013-2017 record is not loaded in this deployment"
            )
        try:
            day = dt.date.fromisoformat(date.strip())
        except ValueError as exc:
            raise ToolError("date must be YYYY-MM-DD") from exc
        name = None
        if station is not None:
            try:
                name = ctx.resolve_station(station)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
        summary = ctx.history.day_summary(day, station=name)
        if summary is None:
            raise ToolError(
                f"{day} is outside the record ({ctx.history.period[0]} to "
                f"{ctx.history.period[1]})"
            )
        ctx.used(RECORD_SOURCE, day.isoformat())
        summary["source"] = RECORD_SOURCE
        return _compact(summary)

    return [
        get_station_now,
        get_city_ranking,
        get_wind_now,
        get_historical_context,
        get_model_forecast,
        get_historical_day,
    ]


@dataclass
class ChatResult:
    answer: str
    data_used: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    usage: dict[str, int]
    cost_usd: float | None
    model: str
    served_by: str | None
    calls: int
    latency_s: float
    stop_reason: str | None
    refused: bool
    truncated: bool
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class DailyCounter:
    """Questions per UTC day (daily cap); in-memory, per process."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self._day = dt.datetime.now(dt.UTC).date()
        self._count = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            today = dt.datetime.now(dt.UTC).date()
            if today != self._day:
                self._day, self._count = today, 0
            if self.cap and self._count >= self.cap:
                return False
            self._count += 1
            return True

    @property
    def used_today(self) -> int:
        return self._count


class ChatService:
    def __init__(
        self,
        settings: Settings,
        spec: DataSpec,
        *,
        source: SnapshotSource,
        forecaster: LiveForecaster | None,
        history: HistoricalContext | None,
        client: Any = None,
        aliases: dict[str, str] | None = None,
    ) -> None:
        self.settings = settings
        self.spec = spec
        self.source = source
        self.forecaster = forecaster
        self.history = history
        self.prompt = load_app_prompt(settings.config_dir / "app.yaml")
        self._client = client
        self.aliases = {k.lower(): v for k, v in (aliases or {}).items()}
        self.model_card_text = (
            forecaster.card().text()
            if forecaster is not None
            else "The forecast model is not loaded in this deployment: say "
            "that model forecasts are unavailable."
        )
        self.counter = DailyCounter(settings.chat_daily_cap)

    @property
    def backend(self) -> str:
        return self.settings.chat_backend

    @property
    def available(self) -> bool:
        if self.backend == "mock":
            return True
        return (
            self._client is not None
            or self.settings.anthropic_api_key is not None
        )

    def system_blocks(self) -> list[dict[str, Any]]:
        """Frozen prompt + model card; the breakpoint on the last block
        caches tools and system."""
        return [
            {"type": "text", "text": self.prompt.system_prompt},
            {
                "type": "text",
                "text": "Model card: " + self.model_card_text,
                "cache_control": {"type": "ephemeral"},
            },
        ]

    def messages(
        self, question: str, history: Sequence[tuple[str, str]] = ()
    ) -> list[dict[str, Any]]:
        limit = QUESTION_MAX_CHARS
        q = question.strip()
        if not q:
            raise ValueError("empty question")
        if len(q) > limit:
            raise ValueError(f"question longer than {limit} characters")
        turns = list(history)[-HISTORY_MAX_TURNS:]
        out: list[dict[str, Any]] = []
        for role, content in turns:
            if role not in ("user", "assistant") or not content.strip():
                continue
            if out and out[-1]["role"] == role:
                out[-1]["content"] += "\n" + content.strip()[:limit]
            else:
                out.append({"role": role, "content": content.strip()[:limit]})
        if out and out[0]["role"] != "user":
            out = out[1:]
        if out and out[-1]["role"] == "user":
            out[-1]["content"] += "\n" + q
        else:
            out.append({"role": "user", "content": q})
        return out

    def _client_or_new(self) -> Any:
        if self._client is not None:
            return self._client
        import anthropic

        key = self.settings.anthropic_api_key
        if key is None:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic(
            api_key=key.get_secret_value(), max_retries=2, timeout=60.0
        )
        return self._client

    def context(self) -> ToolContext:
        snapshot = self.source.get()
        return ToolContext(
            snapshot=snapshot,
            spec=self.spec,
            forecaster=self.forecaster,
            history=self.history,
            aliases=self.aliases,
        )

    def stream(
        self, question: str, history: Sequence[tuple[str, str]] = ()
    ) -> Iterator[ChatEvent]:
        """Yield ``("text", delta)``, ``("tool", call)`` and finally
        ``("done", ChatResult)``."""
        t0 = time.monotonic()
        try:
            messages = self.messages(question, history)
            ctx = self.context()
        except (ValueError, LiveUnavailable) as exc:
            yield ("error", str(exc))
            return
        tools = build_tools(ctx)
        if self.backend == "mock":
            yield from self._mock_stream(question, ctx, tools, t0)
            return
        yield from self._claude_stream(messages, ctx, tools, t0, question)

    def _claude_stream(
        self,
        messages: list[dict[str, Any]],
        ctx: ToolContext,
        tools: list[Any],
        t0: float,
        question: str,
    ) -> Iterator[ChatEvent]:
        client = self._client_or_new()
        settings = self.settings
        extra: dict[str, Any] = {}
        if settings.chat_fallbacks:
            extra = {"fallbacks": "default", "betas": [FALLBACK_BETA]}
        usage: dict[str, int] = {}
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        calls = 0
        stop: str | None = None
        served_by: str | None = None
        refused = truncated = False
        for attempt in (1, 2):
            try:
                runner = client.beta.messages.tool_runner(
                    model=settings.claude_model,
                    max_tokens=settings.chat_max_tokens,
                    system=self.system_blocks(),
                    tools=tools,
                    messages=messages,
                    max_iterations=settings.chat_max_iterations,
                    output_config={"effort": settings.chat_effort},
                    stream=True,
                    **extra,
                )
                for stream in runner:
                    for event in stream:
                        if event.type == "text":
                            text_parts.append(event.text)
                            yield ("text", event.text)
                    message = stream.get_final_message()
                    calls += 1
                    served_by = getattr(message, "model", None)
                    for key in (
                        "input_tokens",
                        "output_tokens",
                        "cache_read_input_tokens",
                        "cache_creation_input_tokens",
                    ):
                        usage[key] = usage.get(key, 0) + int(
                            getattr(message.usage, key, 0) or 0
                        )
                    # report only the answering model's calls (after the
                    # last `fallback` block), only on a `tool_use` stop
                    content = list(message.content)
                    cut = max(
                        (
                            i
                            for i, b in enumerate(content)
                            if b.type == "fallback"
                        ),
                        default=-1,
                    )
                    tool_uses = (
                        [b for b in content[cut + 1 :] if b.type == "tool_use"]
                        if message.stop_reason == "tool_use"
                        else []
                    )
                    for block in tool_uses:
                        call = {"name": block.name, "input": dict(block.input)}
                        tool_calls.append(call)
                        yield ("tool", call)
                    stop = message.stop_reason
                    if stop == "refusal":
                        refused = True
                        break
                    if stop == "max_tokens":
                        truncated = True
                        break
                break
            except ValueError as exc:
                # tool input the SDK could not parse at all (eager input
                # streaming); tools are read-only, so the question is
                # simply re-asked once from the same history
                log.warning("unparseable tool input (%s); retrying once", exc)
                if attempt == 2:
                    yield (
                        "error",
                        "the model produced an unreadable tool call twice; "
                        "try again",
                    )
                    return
                text_parts.clear()
                tool_calls.clear()
                ctx.data_used.clear()
                ctx.calls.clear()
        answer = "".join(text_parts).strip()
        if refused and not answer:
            answer = "I can't help with that request."
        result = ChatResult(
            answer=answer,
            data_used=list(ctx.data_used),
            tool_calls=tool_calls,
            usage=usage,
            cost_usd=estimate_cost(
                usage, settings.claude_model, self.prompt.pricing_usd_per_mtok
            ),
            model=settings.claude_model,
            served_by=served_by,
            calls=calls,
            latency_s=round(time.monotonic() - t0, 3),
            stop_reason=stop,
            refused=refused,
            truncated=truncated,
            backend="claude",
        )
        self._log(question, result)
        yield ("done", result)

    def _mock_stream(
        self, question: str, ctx: ToolContext, tools: list[Any], t0: float
    ) -> Iterator[ChatEvent]:
        by_name = {t.name: t for t in tools}
        q = question.lower()
        picked: list[tuple[str, dict[str, Any]]] = []
        for station in ctx.spec.stations:
            if station.lower() in q:
                picked.append(("get_station_now", {"station": station}))
                break
        if any(
            w in q
            for w in (
                "tonight",
                "tomorrow",
                "forecast",
                "next",
                "later",
                "evolve",
            )
        ):
            picked.append(("get_model_forecast", {"hours": 24}))
        if any(w in q for w in ("wind", "blow", "coming from", "dispers")):
            picked.append(("get_wind_now", {}))
        if any(
            w in q
            for w in (
                "normal",
                "usual",
                "typical",
                "past years",
                "compare",
                "history",
            )
        ):
            picked.append(("get_historical_context", {}))
        if not picked:
            picked.append(("get_city_ranking", {"pollutant": "PM2.5"}))
        outputs = []
        for name, args in picked:
            yield ("tool", {"name": name, "input": args})
            outputs.append(
                f"{name}{_compact(args)} -> {by_name[name].call(args)}"
            )
        text = (
            "Mock backend (no Claude call; set ANTHROPIC_API_KEY and "
            "AIRSENSE_CHAT_BACKEND=claude for real answers). Tool output for "
            f'"{question.strip()[:80]}":\n'
            + "\n".join(outputs)
            + "\nData used: "
            + "; ".join(f"{d['source']} at {d['time']}" for d in ctx.data_used)
        )
        for chunk in text.split("\n"):
            yield ("text", chunk + "\n")
        result = ChatResult(
            answer=text,
            data_used=list(ctx.data_used),
            tool_calls=[{"name": n, "input": a} for n, a in picked],
            usage={},
            cost_usd=0.0,
            model="mock",
            served_by="mock",
            calls=0,
            latency_s=round(time.monotonic() - t0, 3),
            stop_reason="end_turn",
            refused=False,
            truncated=False,
            backend="mock",
        )
        self._log(question, result)
        yield ("done", result)

    def answer(
        self, question: str, history: Sequence[tuple[str, str]] = ()
    ) -> ChatResult:
        result: ChatResult | None = None
        for kind, payload in self.stream(question, history):
            if kind == "error":
                raise RuntimeError(str(payload))
            if kind == "done":
                result = payload
        if result is None:
            raise RuntimeError("chat produced no result")
        return result

    @staticmethod
    def _log(question: str, result: ChatResult) -> None:
        log.info(
            _compact(
                {
                    "event": "chat",
                    "qhash": hashlib.sha256(
                        question.encode("utf-8")
                    ).hexdigest()[:12],
                    "model": result.model,
                    "served_by": result.served_by,
                    "backend": result.backend,
                    "calls": result.calls,
                    "usage": result.usage,
                    "cost_usd": result.cost_usd,
                    "latency_s": result.latency_s,
                    "tools": [c["name"] for c in result.tool_calls],
                    "refused": result.refused,
                    "truncated": result.truncated,
                }
            )
        )
