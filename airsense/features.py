"""Build base features and the notebook's multi-horizon forecast dataset."""

import numpy as np
import pandas as pd

from .aqi import calculate_aqi
from .preprocessing import POLLUTANTS

# Target-time features (evaluated at target hour t+h)
TARGET_TIME_FEATURES = (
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


def build_base_features(df, weather):
    """Return weather, calendar, humidity, rain and AQI features.

    Do not modify the supplied cleaned observations or weather table.
    Retain the original formulas, including the day-of-year heating flag.
    """
    # Added ERA 5 features to the master dataframe
    # Mathematical Relative Humidity
    # Cyclical time features hour, day of week, month
    # Dispersion index from Rain
    # AQI by HJ 633 standard
    result = df.sort_values(by=["station", df.index.name]).copy()

    # Merge ERA5 atmospheric features (boundary layer height, radiation,
    # cloud cover, RH)
    era5_columns = [
        column
        for column in ("era5_pbl", "era5_radiation", "era5_rh", "era5_cloud")
        if column in weather.columns
    ]
    result = result.join(weather[era5_columns], how="left")

    # Mathematical Relative Humidity & Dewpoint Spread from station TEMP
    # and DEWP (Magnus formula)
    result["temp_dewp_spread"] = result["TEMP"] - result["DEWP"]
    saturation_pressure = 6.112 * np.exp(
        (17.67 * result["TEMP"]) / (result["TEMP"] + 243.5)
    )
    vapor_pressure = 6.112 * np.exp(
        (17.67 * result["DEWP"]) / (result["DEWP"] + 243.5)
    )
    result["calc_rh"] = (100.0 * (vapor_pressure / saturation_pressure)).clip(
        0, 100
    )

    # Cyclical time encoding (hour, day of week, month) + Beijing domain flags
    hour = result.index.hour
    day_of_week = result.index.dayofweek
    month = result.index.month
    day_of_year = result.index.dayofyear
    result["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    result["dow_sin"] = np.sin(2 * np.pi * day_of_week / 7.0)
    result["dow_cos"] = np.cos(2 * np.pi * day_of_week / 7.0)
    result["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    result["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    result["is_weekend"] = (day_of_week >= 5).astype(int)
    result["is_rush_hour"] = hour.isin([7, 8, 9, 17, 18, 19]).astype(int)
    # Beijing municipal winter heating season (Nov 15 to Mar 15)
    result["is_heating_season"] = (
        (day_of_year >= 319) | (day_of_year <= 74)
    ).astype(int)

    # Causal Rain Washout EWMA & Pollution Dispersion Index
    result["rain_ewma_12h"] = result.groupby("station")["RAIN"].transform(
        lambda values: values.ewm(halflife=6, min_periods=1).mean()
    )
    result["rain_ewma_24h"] = result.groupby("station")["RAIN"].transform(
        lambda values: values.ewm(halflife=12, min_periods=1).mean()
    )
    if "era5_pbl" in result.columns:
        # Ventilation / Dispersion Index: Boundary Layer Height * Wind Speed
        result["dispersion_index"] = result["era5_pbl"] * (
            result["WSPM"] + 0.5
        )
    result["AQI"] = calculate_aqi(result)
    return result


def build_forecast_dataset(
    base_features,
    validity_mask,
    horizons=range(1, 25),
    lag_steps=(1, 3, 6, 12, 24),
    train_stride=3,
):
    """Return a multi-horizon table and its ordered numeric feature names.

    Match the original issue-hour sampling and target-time split assignment.
    Target-time weather is observed/reanalysis weather, not a forecast known
    at issue time. Build all horizons in memory, as in the original notebook;
    the full dataset can require several GB of RAM.
    """
    # Feature engineering continued
    # Focus on temporal data features
    # Added t-1 to t-24
    # Align traget time features
    # Adding horizon to allow model to predict around the clock
    master = base_features.sort_values(
        by=["station", base_features.index.name]
    ).copy()
    mask = validity_mask.sort_values(
        by=["station", validity_mask.index.name]
    ).copy()
    pollutants = list(POLLUTANTS)
    lag_columns = []

    # Create causal historical pollutant features at issue time t
    for column in pollutants + ["AQI"]:
        # Value at exact forecast issue time t
        lag_columns.append(column)
        for lag in lag_steps:
            lag_column = f"{column}_lag{lag}"
            master[lag_column] = master.groupby("station")[column].shift(lag)
            lag_columns.append(lag_column)

    # Causal 3-hour rolling AQI micro-state ending at time t
    master["AQI_roll3_mean"] = master.groupby("station")["AQI"].transform(
        lambda values: values.rolling(window=3, min_periods=1).mean()
    )
    master["AQI_roll3_max"] = master.groupby("station")["AQI"].transform(
        lambda values: values.rolling(window=3, min_periods=1).max()
    )
    lag_columns.extend(["AQI_roll3_mean", "AQI_roll3_max"])
    target_features = list(TARGET_TIME_FEATURES)

    # Build multi-horizon dataset for horizons h = 1 to 24
    # Note: To keep memory fast & clean, sample issue times every 3 hours
    # for training (00:00, 03:00, ...)
    # and evaluate on ALL issue times (or every hour) for val/test.
    # Downcast numeric features to float32 to cut RAM usage in half
    float_columns = master.select_dtypes(include=["float64"]).columns
    master[float_columns] = master[float_columns].astype("float32")
    grouped_master = master.groupby("station")
    grouped_mask = mask.groupby("station")
    horizon_frames = []
    for horizon in horizons:
        # Target pollutants shifted to t+h
        future_targets = grouped_master[pollutants].shift(-horizon)
        future_targets.columns = [f"target_{col}" for col in pollutants]

        # Ground-truth validity mask shifted to t+h
        future_mask = (
            grouped_mask[pollutants]
            .shift(-horizon)
            .infer_objects(copy=False)
            .astype(bool)
        )
        future_mask.columns = [f"valid_{col}" for col in pollutants]

        # Forecasted weather & calendar covariates at t+h
        future_weather = grouped_master[target_features].shift(-horizon)
        # Split label at t+h
        future_split = grouped_master["split"].shift(-horizon)
        frame = pd.concat(
            [
                master[["station"] + lag_columns],
                future_weather,
                future_targets,
                future_mask,
                future_split.rename("target_split"),
            ],
            axis=1,
        )
        frame["horizon"] = np.int8(horizon)
        # Drop invalid trailing rows
        frame = frame.dropna(subset=["target_split", "PM2.5_lag24"])
        # Keep every 3rd issue hour for 'train' (cuts size by ~66%), keep
        # ALL hours for 'val' and 'test'
        keep = (frame["target_split"] != "train") | (
            frame.index.hour % train_stride == 0
        )
        horizon_frames.append(frame.loc[keep])

    forecast = pd.concat(horizon_frames, axis=0)
    feature_columns = ["horizon"] + lag_columns + target_features
    return forecast, feature_columns
