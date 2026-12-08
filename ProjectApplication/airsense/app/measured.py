"""Station measurements for live mode, from the World Air Quality Index
Project (aqicn.org).

Its API gives each station's latest hourly reading as a US AQI per
pollutant (the EPA scale of 2016), not as concentrations, and no hourly
history. The readings are converted back to ug/m3 here. The API needs a
free token, kept on the server (``AIRSENSE_WAQI_TOKEN``); its terms are
at https://aqicn.org/api/tos/.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)
# urllib3 writes request URLs in its debug and warning lines, and the
# token travels in the query string
logging.getLogger("urllib3").setLevel(logging.ERROR)

WAQI_FEED_URL = "https://api.waqi.info/feed/@{idx}/"
WAQI_STATIONS: dict[str, int] = {
    "Aotizhongxin": 450,
    "Changping": 463,
    "Dingling": 469,
    "Dongsi": 446,
    "Guanyuan": 448,
    "Gucheng": 457,
    "Huairou": 466,
    "Nongzhanguan": 451,
    "Shunyi": 462,
    "Tiantan": 447,
    "Wanliu": 452,
    "Wanshouxigong": 449,
}
"""aqicn.org ids of the 12 stations (from their station pages)."""

MAX_AGE = pd.Timedelta(hours=3)
"""Readings older than this when fetched are not used: the station is
not measuring or not publishing. aqicn often publishes an hour's
reading close to two hours later."""

PROVENANCE: dict[str, str] = {
    "source": (
        "station measurements of the Beijing Municipal Environmental "
        "Monitoring Center via the World Air Quality Index Project "
        "(aqicn.org)"
    ),
    "conversion": (
        "published as a US AQI per pollutant (EPA 2016 scale) and "
        "converted back to ug/m3; gases with 0 C factors, so they are "
        "approximate"
    ),
    "url": "https://aqicn.org/city/beijing/",
}

# 22.414 l/mol: ug/m3 per ppb (ppm for CO and O3) at 0 C, the factors
# aqicn uses for the gases
_MOLAR_VOLUME = 22.414
_AQI_BANDS = (
    (0, 50),
    (51, 100),
    (101, 150),
    (151, 200),
    (201, 300),
    (301, 400),
    (401, 500),
)
_AQI_EDGES = tuple(edge for band in _AQI_BANDS for edge in band)
Bands = tuple[tuple[float, float], ...]
_US_AQI: dict[str, tuple[str, float, Bands]] = {
    # pollutant: (WAQI key, factor to ug/m3, concentration range of each
    # AQI band, in the unit of the standard; the 8-h ozone table ends
    # at AQI 300)
    "PM2.5": (
        "pm25",
        1.0,
        (
            (0, 12.0),
            (12.1, 35.4),
            (35.5, 55.4),
            (55.5, 150.4),
            (150.5, 250.4),
            (250.5, 350.4),
            (350.5, 500.4),
        ),
    ),
    "PM10": (
        "pm10",
        1.0,
        (
            (0, 54),
            (55, 154),
            (155, 254),
            (255, 354),
            (355, 424),
            (425, 504),
            (505, 604),
        ),
    ),
    "SO2": (
        "so2",
        64.066 / _MOLAR_VOLUME,
        (
            (0, 35),
            (36, 75),
            (76, 185),
            (186, 304),
            (305, 604),
            (605, 804),
            (805, 1004),
        ),
    ),
    "NO2": (
        "no2",
        46.006 / _MOLAR_VOLUME,
        (
            (0, 53),
            (54, 100),
            (101, 360),
            (361, 649),
            (650, 1249),
            (1250, 1649),
            (1650, 2049),
        ),
    ),
    "CO": (
        "co",
        28.010 / _MOLAR_VOLUME * 1000.0,
        (
            (0, 4.4),
            (4.5, 9.4),
            (9.5, 12.4),
            (12.5, 15.4),
            (15.5, 30.4),
            (30.5, 40.4),
            (40.5, 50.4),
        ),
    ),
    "O3": (
        "o3",
        47.998 / _MOLAR_VOLUME * 1000.0,
        (
            (0, 0.054),
            (0.055, 0.070),
            (0.071, 0.085),
            (0.086, 0.105),
            (0.106, 0.2),
            (0.2, 0.2),
            (0.2, 0.2),
        ),
    ),
}


def aqi_to_ugm3(pollutant: str, value: float) -> float:
    """Concentration (ug/m3) behind a US AQI sub-index.

    Linear within each EPA band and across the gap between two bands;
    beyond AQI 500 along the last band, as the EPA does. aqicn rounds
    the AQI up, so values come back up to one AQI step high.
    """
    _, factor, bands = _US_AQI[pollutant]
    conc = [c for band in bands for c in band]
    level = max(float(value), 0.0)
    if level <= _AQI_EDGES[-1]:
        found = float(np.interp(level, _AQI_EDGES, conc))
    else:
        slope = (conc[-1] - conc[-2]) / (_AQI_EDGES[-1] - _AQI_EDGES[-2])
        found = conc[-1] + (level - _AQI_EDGES[-1]) * slope
    return found * factor


def fetch_measurements(
    token: str, stations: list[str], *, timeout: int = 10
) -> list[dict[str, Any]]:
    """The latest WAQI payload of each station, in ``stations`` order.

    The stations are asked at once, so a refresh waits one timeout at
    most. A failed request leaves that station's payload empty; errors
    are logged by type only, as their text can hold the request URL and
    so the token.
    """

    def one(station: str) -> dict[str, Any]:
        idx = WAQI_STATIONS.get(station)
        if idx is None:
            return {}
        try:
            response = requests.get(
                WAQI_FEED_URL.format(idx=idx),
                params={"token": token},
                timeout=timeout,
            )
            response.raise_for_status()
            body = response.json()
        except (requests.RequestException, ValueError) as exc:
            log.warning(
                "no measurement for %s (%s)", station, type(exc).__name__
            )
            return {}
        return body if isinstance(body, dict) else {}

    with ThreadPoolExecutor(max_workers=max(len(stations), 1)) as pool:
        return list(pool.map(one, stations))


def _value(entry: Any) -> float:
    """The number of an ``iaqi`` entry ({"v": 52}), NaN if none."""
    value = entry.get("v") if isinstance(entry, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return np.nan
    return float(value) if np.isfinite(value) else np.nan


def _reading(station: str, payload: Any) -> dict[str, Any] | None:
    """Time and six concentrations of one payload, or None."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict) or payload.get("status") != "ok":
        if payload:
            message = str(data or payload)[:80]
            log.warning("no measurement for %s: %s", station, message)
        return None
    # the demo token answers every request with Shanghai
    if data.get("idx") != WAQI_STATIONS.get(station):
        log.warning("aqicn answered for another station than %s", station)
        return None
    when = data.get("time")
    stamp = when.get("iso") if isinstance(when, dict) else None
    if not isinstance(stamp, str):
        return None
    try:
        parsed: object = pd.Timestamp(stamp)
    except ValueError:
        return None
    # an empty string parses to NaT, which is not a Timestamp
    if not isinstance(parsed, pd.Timestamp) or parsed.tzinfo is None:
        return None
    time = parsed.tz_convert("Asia/Shanghai")
    iaqi = data.get("iaqi")
    found = iaqi if isinstance(iaqi, dict) else {}
    row: dict[str, Any] = {"station": station, "time": time}
    for pollutant, (key, _, _) in _US_AQI.items():
        value = _value(found.get(key))
        row[pollutant] = (
            np.nan if np.isnan(value) else aqi_to_ugm3(pollutant, value)
        )
    return row


def measurement_table(
    payloads: list[dict[str, Any]], stations: list[str], at: pd.Timestamp
) -> pd.DataFrame | None:
    """Readings at most ``MAX_AGE`` old at ``at`` (the fetch time): one
    row per station (time, station, the six pollutants in ug/m3); None
    when no station has one."""
    rows = []
    for i, station in enumerate(stations):
        row = _reading(station, payloads[i] if i < len(payloads) else {})
        if row is None or np.isnan(row["PM2.5"]):
            continue
        if not at - MAX_AGE <= row["time"] <= at + pd.Timedelta(minutes=15):
            continue
        rows.append(row)
    if not rows:
        return None
    table = pd.DataFrame(rows)
    return table[["time", "station", *_US_AQI]].reset_index(drop=True)
