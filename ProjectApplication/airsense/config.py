"""Runtime settings and the data specification.

Runtime settings come from environment variables (prefix ``AIRSENSE_``)
or a git-ignored ``.env`` file.  The data specification (period,
stations, columns, validation ranges) comes from ``configs/data.yaml``
and is validated by :class:`DataSpec`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
CONFIG_DIR = REPO_DIR / "configs"

DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-5"
"""Model used by the chatbot: the current Sonnet-class model."""


class Settings(BaseSettings):
    """Process-level settings; secrets never have defaults."""


    model_config = SettingsConfigDict(
        env_prefix="AIRSENSE_",
        env_file=".env",
        extra="ignore",
        env_ignore_empty=True,
    )

    data_dir: Path = Field(
        default=Path("data"),
        description="Root of raw/external/interim/processed",
    )
    config_dir: Path = Field(
        default=CONFIG_DIR, description="Directory holding the YAML configs"
    )
    claude_model: str = Field(default=DEFAULT_CLAUDE_MODEL)
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias="ANTHROPIC_API_KEY"
    )
    # backend and chatbot
    chat_backend: Literal["claude", "mock"] = Field(
        default="claude",
        description="'mock' answers from the tools alone, without a key",
    )
    
    chat_max_tokens: int = Field(
        default=8192, ge=64, le=64000, description="per model call"
    )
    chat_max_iterations: int = Field(
        default=6, ge=1, le=12, description="model calls per question"
    )
    chat_effort: Literal["low", "medium", "high"] = "low"
    chat_fallbacks: bool = Field(
        default=True,
        description="send fallbacks='default' (server-side refusal "
        "fallback beta); false = off",
    )
    chat_rate_limit: str = Field(
        default="10/minute", description="slowapi limit per client IP"
    )
    chat_daily_cap: int = Field(
        default=300, ge=0, description="questions per UTC day, 0 = no cap"
    )
    live_fixture: Path | None = Field(
        default=None,
        description="serve this frozen capture instead of calling Open-Meteo",
    )
    waqi_token: SecretStr | None = Field(
        default=None,
        description="World Air Quality Index Project token: live mode then "
        "shows the stations' measurements instead of the CAMS field",
    )
    snapshot_ttl_s: int = Field(default=600, ge=30)
    stack_dir: Path | None = Field(
        default=None,
        description="folder with the stack_<pollutant>.joblib files",
    )
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def external_dir(self) -> Path:
        return self.data_dir / "external"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return (
            self.data_dir.parent / "models"
            if self.data_dir.name == "data"
            else Path("models")
        )

    @property
    def bias_map_path(self) -> Path:
        return self.external_dir / "bias_quantiles.json"

    @property
    def station_map_path(self) -> Path:
        return self.external_dir / "station_quantiles.json"

    @property
    def stack_path(self) -> Path:
        """Model files from ``airsense stack import``; git-ignored."""
        return self.stack_dir or (self.models_dir / "stack")

    @property
    def stack_lock_path(self) -> Path:
        """Tracked record of the model files the server may load, with
        their skill tables."""
        return self.config_dir / "stack.lock.json"

    @property
    def team_master_path(self) -> Path:
        return self.interim_dir / "team_master.parquet"

    @property
    def stack_archive_path(self) -> Path:
        return self.processed_dir / "stack_forecasts.parquet"

    @property
    def bjmemc_dir(self) -> Path:
        """Day files of the station readings after the UCI file."""
        return self.raw_dir / "bjmemc"

    @property
    def test_era5_dir(self) -> Path:
        """ERA5 at the stations and the city point for the test year."""
        return self.raw_dir / "era5_test"

    @property
    def test_forecasts_path(self) -> Path:
        return self.processed_dir / "test_forecasts.parquet"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class Period(BaseModel):
    start: str
    end: str


class RawSpec(BaseModel):
    stations_dir: str = "raw/stations"
    file_glob: str = "PRSA_Data_*_20130301-20170228.csv"
    uci_url: str


class InterimSpec(BaseModel):
    stations_file: str = "interim/stations.parquet"


class DataSpec(BaseModel):
    """Contents of ``configs/data.yaml``."""

    timezone: str = "Asia/Shanghai"
    period: Period
    raw: RawSpec
    interim: InterimSpec
    stations: list[str]
    pollutants: list[str]
    weather: list[str]
    wind_direction: str = "wd"
    ranges: dict[str, tuple[float, float]]
    compass_points: list[str]

    @model_validator(mode="after")
    def _check_consistency(self) -> DataSpec:
        if len(set(self.stations)) != len(self.stations):
            raise ValueError("duplicate station names in spec")
        unknown = [c for c in self.ranges if c not in self.measurement_columns]
        if unknown:
            raise ValueError(f"ranges given for unknown columns: {unknown}")
        for col, (lo, hi) in self.ranges.items():
            if lo >= hi:
                raise ValueError(f"range for {col} must satisfy lo < hi")
        if len(self.compass_points) != 16:
            raise ValueError("compass_points must list the 16 compass points")
        return self

    @property
    def measurement_columns(self) -> list[str]:
        return [*self.pollutants, *self.weather]

    @property
    def columns(self) -> list[str]:
        """Column order of the interim table."""
        return [
            "time",
            "station",
            *self.measurement_columns,
            self.wind_direction,
        ]

    def time_index(self) -> pd.DatetimeIndex:
        """Expected hourly, tz-aware index for one station."""
        return pd.date_range(
            self.period.start, self.period.end, freq="h", tz=self.timezone
        )

    @property
    def expected_hours(self) -> int:
        return len(self.time_index())

    @property
    def expected_rows(self) -> int:
        return self.expected_hours * len(self.stations)


def load_data_spec(path: Path | None = None) -> DataSpec:
    """Load and validate ``configs/data.yaml`` (or the given path)."""
    spec_path = path or (get_settings().config_dir / "data.yaml")
    with open(spec_path, encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    return DataSpec.model_validate(raw)
