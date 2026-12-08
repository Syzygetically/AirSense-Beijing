"""Wind conventions.

Meteorological direction is where the wind blows FROM. The vector
components point DOWNWIND: ``u = -speed * sin(theta)`` (positive
eastward), ``v = -speed * cos(theta)`` (positive northward).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COMPASS_POINTS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]  # fmt: skip
COMPASS_DEGREES = {name: i * 22.5 for i, name in enumerate(COMPASS_POINTS)}
DEFAULT_CALM_THRESHOLD_MS = 0.5


def compass_to_degrees(wd: pd.Series) -> pd.Series:
    """16-point compass labels to degrees; NaN if missing or unknown."""
    return wd.astype(object).map(COMPASS_DEGREES).astype("float32")


def direction_speed_to_uv(
    direction_deg: pd.Series, speed: pd.Series
) -> tuple[pd.Series, pd.Series]:
    rad = np.deg2rad(direction_deg.to_numpy(dtype="float64"))
    spd = speed.to_numpy(dtype="float64")
    u = pd.Series(
        (-spd * np.sin(rad)).astype("float32"),
        index=direction_deg.index,
        name="u",
    )
    v = pd.Series(
        (-spd * np.cos(rad)).astype("float32"),
        index=direction_deg.index,
        name="v",
    )
    return u, v
