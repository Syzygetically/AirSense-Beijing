"""Read Open-Meteo CSV exports containing a metadata preamble."""

import csv
from pathlib import Path

import pandas as pd

# Rename columns cleanly
WEATHER_COLUMNS = {
    "temperature_2m": "era5_temp",
    "surface_pressure": "era5_pres",
    "dew_point_2m": "era5_dewp",
    "relative_humidity_2m": "era5_rh",
    "direct_radiation": "era5_radiation",
    "boundary_layer_height": "era5_pbl",
    "cloud_cover": "era5_cloud",
    "wind_speed_100m": "era5_wind_speed",
    "wind_direction_100m": "era5_wind_direction",
}


def load_weather(path):
    """Return time-indexed weather with consistently named feature columns.

    Match variable names independently of their displayed unit notation,
    allowing both W/m2 and W/m². Values and units are not converted.
    """
    # Weather csv (ERA5 data)
    # Open-Meteo files contain metadata before the actual CSV header
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header_row = next(
            (
                index
                for index, row in enumerate(reader)
                if row and row[0].strip().lower() == "time"
            ),
            None,
        )
    if header_row is None:
        raise ValueError(f"No time header found in weather CSV: {path}")

    weather = pd.read_csv(path, skiprows=header_row, encoding="utf-8-sig")
    weather.columns = weather.columns.str.strip()
    weather["time"] = pd.to_datetime(weather["time"])
    weather = weather.set_index("time").sort_index()
    rename_map = {
        column: WEATHER_COLUMNS[column.split(" (")[0]]
        for column in weather.columns
        if column.split(" (")[0] in WEATHER_COLUMNS
    }
    return weather.rename(columns=rename_map)
