"""Prepare model inputs and evaluate the original ERA5 ablation."""

import gc

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .metrics import evaluate_model_predictions


def prepare_model_data(forecast_df):
    """Return train/validation/test frames and ordered numeric features.

    Use the original category encoding, float32 conversion and exclusions.
    Work on a copy so the Part 3 dataset remains unchanged.
    """
    # Load forecast_df cleanly with float32 dtypes
    prepared = forecast_df.copy()
    for column in prepared.columns:
        if column in ("station", "target_split"):
            prepared[column] = prepared[column].astype("category")
        elif column == "horizon":
            prepared[column] = prepared[column].astype("int8")
        elif column.startswith("valid_"):
            prepared[column] = prepared[column].astype(bool)
        elif prepared[column].dtype == "float64":
            prepared[column] = prepared[column].astype("float32")

    if "station_id" not in prepared.columns:
        prepared["station_id"] = prepared["station"].cat.codes.astype("int8")
    exclude_prefixes = ("target_", "valid_")
    exclude_exact = {"station", "target_split"}
    numeric_columns = set(prepared.select_dtypes(include=[np.number]).columns)
    model_features = [
        column
        for column in prepared.columns
        if column in numeric_columns
        and not column.startswith(exclude_prefixes)
        and column not in exclude_exact
    ]
    # Separate Train and Test sets (Test = Sep 2016 - Feb 2017)
    train = prepared.loc[prepared["target_split"] == "train"].copy()
    validation = prepared.loc[prepared["target_split"] == "val"].copy()
    test = prepared.loc[prepared["target_split"] == "test"].copy()
    return train, validation, test, model_features


def evaluate_era5_ablation(train_df, test_df, model_features, max_iter=500):
    """Compare PM2.5 HistGBM with and without the selected ERA5 features.

    Keep the original internal early-stopping split and test-set reporting.
    Results are diagnostic; this function does not tune on test targets.
    """
    # LightGBM crashes. RIP, we are swithich to HGBR of sklearn
    # Study on usefulness of ERA 5 Data
    era5_columns = [
        column
        for column in (
            "era5_pbl",
            "era5_radiation",
            "era5_rh",
            "era5_cloud",
            "dispersion_index",
        )
        if column in model_features
    ]
    without_era5 = [
        column for column in model_features if column not in era5_columns
    ]
    valid = (
        train_df["valid_PM2.5"].to_numpy()
        & train_df["target_PM2.5"].notna().to_numpy()
    )
    results = []
    for label, features in [
        ("Without ERA5 Features", without_era5),
        ("With ERA5 Features", model_features),
    ]:
        model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=50,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=42,
        )
        model.fit(
            train_df.loc[valid, features], train_df.loc[valid, "target_PM2.5"]
        )
        predictions = model.predict(test_df[features])
        results.append(
            evaluate_model_predictions(
                test_df, predictions, "PM2.5", f"HistGBM ({label})"
            )
        )
        del model
        gc.collect()
    return pd.DataFrame(results)
