"""Merge station observations and run the research cleaning pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd

from .imputation import apply_adaptive_guardrail, spatial_idw_impute
from .stations import BEIJING_STATIONS

POLLUTANTS = ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")
# Conversion of labels to degrees
WIND_DIRECTIONS = {
    direction: position * 22.5
    for position, direction in enumerate(
        (
            "N",
            "NNE",
            "NE",
            "ENE",
            "E",
            "ESE",
            "SE",
            "SSE",
            "S",
            "SSW",
            "SW",
            "WSW",
            "W",
            "WNW",
            "NW",
            "NNW",
        )
    )
}


def load_station_data(stations_dir, stations=None):
    """Return merged observations and their original pollutant validity mask.

    Split labels follow the original target-date boundaries. Capture masks
    before any filling, and keep station/time order consistent throughout.
    """
    if stations is None:
        stations = BEIJING_STATIONS
    paths = sorted(Path(stations_dir).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No station CSV files in {stations_dir}")

    # Merge csvs and reindex
    # datetime added and converted to index and other time and number columns
    # dropped
    # All 12 datasets are merged into one dataframe and saved as a csv file
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["datetime"] = pd.to_datetime(
            frame[["year", "month", "day", "hour"]]
        )
        frame = frame.set_index("datetime").drop(
            columns=["No", "year", "month", "day", "hour"]
        )
        frames.append(frame)

    merged = pd.concat(frames).sort_values(by=["station", "datetime"])
    # Attach station coordinates for spatial distance weighting & model
    # features
    merged["lat"] = merged["station"].map(
        lambda station: stations[station]["lat"]
    )
    merged["lon"] = merged["station"].map(
        lambda station: stations[station]["lon"]
    )
    # Save boolean ground-truth mask of genuine sensor readings BEFORE any
    # imputation
    validity_mask = merged[list(POLLUTANTS)].notna().copy()
    validity_mask["station"] = merged["station"]

    # Define strict chronological splits BEFORE any imputation
    # Train: Mar 2013 - Feb 2016 | Val: Mar - Aug 2016 | Test: Sep 2016 - Feb
    # 2017
    merged["split"] = "train"
    validation = (merged.index >= "2016-03-01") & (merged.index < "2016-09-01")
    merged.loc[validation, "split"] = "val"
    merged.loc[merged.index >= "2016-09-01", "split"] = "test"
    return merged, validity_mask


def _fill_spatial(df, columns, station_weights, buffer, window):
    """Fill missing entries with spatial candidates accepted by guardrails."""
    candidates = spatial_idw_impute(df, columns, station_weights)
    accepted = apply_adaptive_guardrail(
        df, candidates, columns, buffer=buffer, x=window
    )
    df[columns] = df[columns].fillna(accepted)
    return df


def _fill_historical(df, columns, buffer, window):
    """Use training-period station/month/hour means as guarded fallback."""
    work = df.assign(month=df.index.month, hour=df.index.hour)
    # Compute historical averages ONLY on the training split to prevent data
    # leakage
    means = (
        work.loc[work["split"] == "train"]
        .groupby(["station", "month", "hour"])[columns]
        .mean()
    )
    candidates = work.join(
        means, on=["station", "month", "hour"], rsuffix="_hist"
    )[[f"{column}_hist" for column in columns]]
    candidates.columns = columns
    accepted = apply_adaptive_guardrail(
        df, candidates, columns, buffer=buffer, x=window
    )
    df[columns] = df[columns].fillna(accepted)
    return df


# Time to fill NaN values for polutants.
def fill_pollutants(df, station_weights, buffer=0.3, window=5):
    """Apply limited forward fill, spatial fill and historical fallback."""
    result = df.sort_values(by=["station", df.index.name]).copy()
    columns = list(POLLUTANTS)
    # Step 1: Causal Short-Window Forward Fill to avoid data leakage
    result[columns] = result.groupby("station")[columns].transform(
        lambda group: group.ffill(limit=3)
    )
    # Step 2: Spatial Distance-Weighted Neighbor Imputation + Causal Guardrail
    result = _fill_spatial(result, columns, station_weights, buffer, window)
    # Step 3: Train-Only Historical Hourly Group Mean Fallback + Causal
    # Guardrail
    return _fill_historical(result, columns, buffer, window)


# Fill the temperature, pressure and dew point values
def fill_weather(df, weather, station_weights, buffer=0.2, window=3):
    """Fill temperature, pressure, dew point and rainfall observations."""
    result = df.sort_values(by=["station", df.index.name]).copy()
    columns = ["TEMP", "PRES", "DEWP"]
    # Step 1: Causal Short-Window Forward Fill
    result[columns] = result.groupby("station")[columns].transform(
        lambda group: group.ffill(limit=3)
    )
    # Step 2: Spatial Distance-Weighted Neighbor Imputation + Causal Guardrail
    result = _fill_spatial(result, columns, station_weights, buffer, window)
    # Step 3: ERA5 Reanalysis Fallback
    fallback_columns = {
        "TEMP": "era5_temp",
        "PRES": "era5_pres",
        "DEWP": "era5_dewp",
    }
    for column, weather_column in fallback_columns.items():
        if weather_column in weather.columns:
            fallback = weather[weather_column].reindex(result.index)
            result[column] = result[column].fillna(fallback)

    # Rain filling
    # Step 1: Forward fill max 2 hours per station
    result["RAIN"] = result.groupby("station")["RAIN"].transform(
        lambda group: group.ffill(limit=2)
    )
    # Step 2: Spatial distance-weighted neighbor rain
    rain_candidates = spatial_idw_impute(result, ["RAIN"], station_weights)[
        "RAIN"
    ]
    result["RAIN"] = result["RAIN"].fillna(rain_candidates)
    return result


# Let's deal with wind
# First convert the wind speed and directions into vector form
# But wind speed is still to valuable to drop, so keep both
def fill_wind(df, station_weights, buffer=0.2, window=3):
    """Convert wind to U/V components, fill them and reconstruct speed.

    Retain the original signed-mean guardrail formula. Its behavior on
    negative wind components is intentionally unchanged in this refactor.
    """
    result = df.sort_values(by=["station", df.index.name]).copy()
    direction_radians = np.radians(result["wd"].map(WIND_DIRECTIONS))
    # Vectorize the wind
    result["U"] = -result["WSPM"] * np.sin(direction_radians)
    result["V"] = -result["WSPM"] * np.cos(direction_radians)

    columns = ["U", "V"]
    # Step 1: Causal Short-Window Forward Fill
    result[columns] = result.groupby("station")[columns].transform(
        lambda group: group.ffill(limit=3)
    )
    # Step 2: Spatial Distance-Weighted Neighbor Imputation + Causal Guardrail
    result = _fill_spatial(result, columns, station_weights, buffer, window)
    # Step 3: Train-Only Historical Hourly Group Mean Fallback + Causal
    # Guardrail
    result = _fill_historical(result, columns, buffer, window)
    # Reconstruct wind speed using Pythagorean theorem
    valid_vectors = result["U"].notna() & result["V"].notna()
    result.loc[valid_vectors, "WSPM"] = np.sqrt(
        result.loc[valid_vectors, "U"] ** 2
        + result.loc[valid_vectors, "V"] ** 2
    )
    # Drop raw direction columns
    return result.drop(columns="wd")


def preprocess_station_data(
    stations_dir,
    weather,
    station_weights,
    output_dir=None,
    stations=None,
):
    """Return cleaned observations and masks, optionally saving each stage.

    Keep data in memory between stages instead of re-reading CSV files.
    Intermediate filenames match the original research notebook. Existing
    observations and unresolved missing values follow the original rules.
    """
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    def save(frame, filename):
        if output_dir is not None:
            frame.to_csv(output_dir / filename, index=True)

    cleaned, validity_mask = load_station_data(stations_dir, stations)
    save(validity_mask, "valid_target_mask.csv")
    save(cleaned, "master_merged.csv")
    cleaned = fill_pollutants(cleaned, station_weights)
    save(cleaned, "master_pollutants_filled.csv")
    cleaned = fill_weather(cleaned, weather, station_weights)
    save(cleaned, "master_weather_filled.csv")
    cleaned = fill_wind(cleaned, station_weights)
    save(cleaned, "master_weather_wind_filled.csv")
    return cleaned, validity_mask
