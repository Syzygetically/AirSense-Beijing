"""Evaluate saved ensembles and reconstruct the derived research AQI."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from .aqi import calculate_aqi
from .metrics import evaluate_model_predictions
from .preprocessing import POLLUTANTS


def predict_bundle(bundle, frame):
    """Return non-negative base and stacked predictions in feature order."""
    features = frame[bundle["features"]]
    predictions = {
        name: np.clip(bundle[key].predict(features), 0, None)
        for name, key in (
            ("HistGBM", "hgb"),
            ("XGBoost", "xgb"),
            ("CatBoost", "cat"),
        )
    }
    meta_features = np.column_stack(list(predictions.values()))
    predictions["Stacking Ensemble (Ridge)"] = np.clip(
        bundle["ridge"].predict(meta_features), 0, None
    )
    return predictions


def evaluate_ensembles(test_df, models_dir):
    """Return forecast rows and component/ensemble/AQI test metrics.

    Reuse one AQI implementation; retain the original all-six-valid rule.
    Load and score saved bundles without repeating their training.
    """
    # Predict and verify AQI
    # Reconstruct all individual & stacked metrics from saved
    # ./Models/stack_*.joblib files
    models_dir = Path(models_dir)
    predictions = pd.DataFrame(index=test_df.index)
    predictions["station"] = test_df["station"].values
    predictions["horizon"] = test_df["horizon"].to_numpy()
    results = []
    for pollutant in POLLUTANTS:
        bundle = joblib.load(models_dir / f"stack_{pollutant}.joblib")
        if "station_categories" in bundle:
            station_ids = test_df["station"].map(
                {
                    station: code
                    for code, station in enumerate(
                        bundle["station_categories"]
                    )
                }
            )
            if station_ids.isna().any() or not np.array_equal(
                station_ids.to_numpy(), test_df["station_id"].to_numpy()
            ):
                raise ValueError("Station encoding differs from saved model")
        model_predictions = predict_bundle(bundle, test_df)
        for name, values in model_predictions.items():
            results.append(
                evaluate_model_predictions(test_df, values, pollutant, name)
            )
        predictions[f"pred_{pollutant}"] = model_predictions[
            "Stacking Ensemble (Ridge)"
        ]
        predictions[f"true_{pollutant}"] = test_df[
            f"target_{pollutant}"
        ].to_numpy()
        predictions[f"valid_{pollutant}"] = test_df[
            f"valid_{pollutant}"
        ].to_numpy()
        del bundle

    # CO in Beijing dataset is in ug/m3 -> divide by 1000 to convert to mg/m3
    # This conversion is handled inside calculate_aqi.
    for prefix in ("pred", "true"):
        concentrations = predictions[
            [f"{prefix}_{pollutant}" for pollutant in POLLUTANTS]
        ].copy()
        concentrations.columns = list(POLLUTANTS)
        predictions[f"{prefix}_AQI"] = calculate_aqi(concentrations)
    all_valid = predictions[
        [f"valid_{pollutant}" for pollutant in POLLUTANTS]
    ].all(axis=1)
    actual = predictions.loc[all_valid, "true_AQI"]
    predicted = predictions.loc[all_valid, "pred_AQI"]
    results.append(
        {
            "Model": "Stacking Ensemble (Reconstructed)",
            "Pollutant": "AQI (HJ 633)",
            "MAE": round(mean_absolute_error(actual, predicted), 2),
            "RMSE": round(root_mean_squared_error(actual, predicted), 2),
            "N_Valid": int(all_valid.sum()),
        }
    )
    return predictions, pd.DataFrame(results)


def save_evaluation(predictions, summary, output_dir):
    """Save test forecast rows and the metric table to an explicit folder."""
    # Permanently save predictions and metrics summary
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        output_dir / "test_predictions_stack.csv",
        index=True,
        chunksize=100000,
    )
    summary.to_csv(output_dir / "ensemble_metrics_summary.csv", index=False)
