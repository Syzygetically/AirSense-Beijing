"""Frozen JSON schema of the web explorer's static data files."""

from __future__ import annotations

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.3"
"""Version written into the day files, meta.json and API records."""

POLLUTANT_KEYS = {
    "PM2.5": "pm25",
    "PM10": "pm10",
    "SO2": "so2",
    "NO2": "no2",
    "CO": "co",
    "O3": "o3",
}
"""Pollutant name -> its key in the day files and API records."""


class StationHour(BaseModel):
    """One station at one hour: concentrations in ug/m3 (CO too), wind
    components in m/s."""

    pm25: float | None = None
    pm10: float | None = None
    so2: float | None = None
    no2: float | None = None
    co: float | None = None
    o3: float | None = None
    aqi: int | None = Field(
        default=None, description="HJ 633-2026 hourly AQI from measured values"
    )
    cat: int | None = Field(default=None, description="AQI level 1-6")
    primary: str | None = Field(
        default=None, description="primary pollutant(s), '+'-joined"
    )
    est_a: float | None = Field(
        default=None,
        description="first model layer: forecast of the target valid at "
        "this hour, issued Meta.model_leads['est_a'] hours earlier",
    )
    est_b: float | None = Field(
        default=None,
        description="second model layer: the same at the lead time "
        "Meta.model_leads['est_b']",
    )
    fc_a: dict[str, float] | None = Field(
        default=None,
        description="test year: the six pollutants forecast for this "
        "hour Meta.model_leads['est_a'] hours earlier",
    )
    fc_b: dict[str, float] | None = Field(
        default=None,
        description="test year: the same at the lead time "
        "Meta.model_leads['est_b']",
    )
    u: float | None = Field(
        default=None, description="eastward wind component from station data"
    )
    v: float | None = Field(
        default=None, description="northward wind component from station data"
    )
    wspm: float | None = None
    calm: bool | None = None
    temp: float | None = Field(
        default=None,
        description="station air temperature, degC (imputed where flagged)",
    )
    imputed: bool = Field(
        default=False,
        description="any station weather value imputed this hour",
    )


class HourRecord(BaseModel):
    t: str = Field(description="ISO 8601 with +08:00 offset")
    stations: dict[str, StationHour]


class DayFile(BaseModel):
    schema_version: str = SCHEMA_VERSION
    date: str
    tz: str = "Asia/Shanghai"
    target: str = "PM2.5"
    standard: str = "hj633-2026"
    hours: list[HourRecord]


class StationInfo(BaseModel):
    station: str
    name_zh: str
    lat: float
    lon: float
    source: str
    verified: bool


class Meta(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    period_start: str
    period_end: str
    standard: str = "hj633-2026"
    target: str = "PM2.5"
    model_runs: dict[str, str] = Field(
        default_factory=dict, description="est_a / est_b -> run id"
    )
    model_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    model_leads: dict[str, int] = Field(
        default_factory=dict,
        description="est_a / est_b -> lead time in hours",
    )
    in_sample_before: str | None = Field(
        default=None,
        description="date before which the forecast layers are in-sample "
        "(training/validation)",
    )
    attributions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    scores: dict[str, dict[str, dict[str, float]]] = Field(
        default_factory=dict,
        description="test year: pollutant key -> lead time (h) -> mae "
        "and persistence_mae (ug/m3) and n, on the measured values",
    )
