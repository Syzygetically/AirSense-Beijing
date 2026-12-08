"""Calculate the notebook's derived air-quality index from concentrations.

The original breakpoints and per-row calculation are retained for research.
Required averaging periods and official-standard compliance need review.
"""

import numpy as np
import pandas as pd

# Chinese AQI Calculation (HJ 633 Standard)
# Note: CO in Beijing dataset is in ug/m3 -> divide by 1000 for mg/m3
# breakpoints
IAQI_BREAKPOINTS = {
    "PM2.5": (
        [0, 35, 75, 115, 150, 250, 350, 500],
        [0, 50, 100, 150, 200, 300, 400, 500],
    ),
    "PM10": (
        [0, 50, 150, 250, 350, 420, 500, 600],
        [0, 50, 100, 150, 200, 300, 400, 500],
    ),
    "SO2": (
        [0, 150, 500, 650, 800, 1600, 2100, 2620],
        [0, 50, 100, 150, 200, 300, 400, 500],
    ),
    "NO2": (
        [0, 100, 200, 700, 1200, 2340, 3090, 3840],
        [0, 50, 100, 150, 200, 300, 400, 500],
    ),
    "CO_mg": (
        [0, 5, 10, 35, 60, 90, 120, 150],
        [0, 50, 100, 150, 200, 300, 400, 500],
    ),
    "O3": (
        [0, 160, 200, 300, 400, 800, 1000, 1200],
        [0, 50, 100, 150, 200, 300, 400, 500],
    ),
}


def compute_iaqi_series(conc, bp_c, bp_i):
    """Interpolate concentration breakpoints, clipping to index 0-500."""
    return np.interp(conc, bp_c, bp_i, left=0, right=500)


def calculate_aqi(df):
    """Return the maximum pollutant subindex with original missing rules.

    Input concentration columns use ug/m3, including CO. All-missing rows
    remain missing; otherwise the row maximum skips missing subindices.
    """
    subindices = pd.DataFrame(index=df.index)
    pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    for pollutant in ["PM2.5", "PM10", "SO2", "NO2", "O3"]:
        subindices[pollutant] = compute_iaqi_series(
            df[pollutant].to_numpy(), *IAQI_BREAKPOINTS[pollutant]
        )
    subindices["CO"] = compute_iaqi_series(
        (df["CO"] / 1000.0).to_numpy(), *IAQI_BREAKPOINTS["CO_mg"]
    )
    aqi = subindices.max(axis=1)
    return aqi.mask(df[pollutants].isna().all(axis=1), np.nan)
