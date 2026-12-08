"""Evaluate pollutant predictions against original valid sensor targets."""

import numpy as np


def evaluate_model_predictions(
    df_eval, y_pred, target_col="PM2.5", model_name="Model"
):
    """Return MAE, RMSE and valid-row count with the original scoring rules.

    Requires scikit-learn >= 1.4 when called. Import it on demand so weather
    loading and imputation do not require the model-training dependencies.
    """
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    valid_col = f"valid_{target_col}"
    true_col = f"target_{target_col}"
    predictions = np.asarray(y_pred)
    mask = (
        df_eval[valid_col].astype(bool)
        & df_eval[true_col].notna()
        & ~np.isnan(predictions)
    )
    true_values = df_eval.loc[mask, true_col].to_numpy()
    # Concentrations cannot be negative
    predicted_values = np.clip(predictions[mask], 0, None)
    return {
        "Model": model_name,
        "Pollutant": target_col,
        "MAE": round(mean_absolute_error(true_values, predicted_values), 2),
        "RMSE": round(
            root_mean_squared_error(true_values, predicted_values), 2
        ),
        "N_Valid": int(mask.sum()),
    }
