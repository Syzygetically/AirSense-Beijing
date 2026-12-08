"""Evaluate the original persistence, climatology and PM2.5 Ridge baselines."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import evaluate_model_predictions
from .preprocessing import POLLUTANTS


def evaluate_baselines(train_df, test_df, pollutants=POLLUTANTS):
    """Return baseline metrics with the notebook's original scoring masks.

    Different baselines can have different valid-row counts because missing
    predictions are excluded. Preserve the original climatology construction
    from training targets, including its horizon-expanded rows.
    """
    baseline_results = []
    for pollutant in pollutants:
        # Baseline 1: Persistence (predict value at issue time t)
        persistence = test_df[pollutant].to_numpy()
        baseline_results.append(
            evaluate_model_predictions(
                test_df, persistence, pollutant, "1. Persistence (y_t)"
            )
        )

        # Baseline 2: Historical Climatology (Train mean by station,
        # target month, target hour)
        # Reconstruct target timestamp = issue_time + horizon hours
        train_target_time = pd.DatetimeIndex(
            train_df.index + pd.to_timedelta(train_df["horizon"], unit="h")
        )
        test_target_time = pd.DatetimeIndex(
            test_df.index + pd.to_timedelta(test_df["horizon"], unit="h")
        )
        target_column = f"target_{pollutant}"
        climatology = (
            train_df.assign(
                t_month=train_target_time.month, t_hour=train_target_time.hour
            )
            .groupby(["station", "t_month", "t_hour"], observed=True)[
                target_column
            ]
            .mean()
        )
        lookup = pd.DataFrame(
            {
                "station": test_df["station"].to_numpy(),
                "t_month": test_target_time.month,
                "t_hour": test_target_time.hour,
            },
            index=test_df.index,
        )
        predicted = lookup.join(
            climatology, on=["station", "t_month", "t_hour"]
        )[target_column].to_numpy()
        baseline_results.append(
            evaluate_model_predictions(
                test_df, predicted, pollutant, "2. Historical Climatology"
            )
        )

    # Baseline 3: Simple Weather + Current State Ridge Regression (for PM2.5)
    simple_features = [
        "horizon",
        "PM2.5",
        "TEMP",
        "PRES",
        "DEWP",
        "RAIN",
        "U",
        "V",
        "WSPM",
        "hour_sin",
        "hour_cos",
    ]
    valid = (
        train_df["valid_PM2.5"].astype(bool) & train_df["target_PM2.5"].notna()
    )
    ridge = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=10.0),
    )
    ridge.fit(
        train_df.loc[valid, simple_features].astype(np.float64),
        train_df.loc[valid, "target_PM2.5"].astype(np.float64),
    )
    predicted = ridge.predict(test_df[simple_features].astype(np.float64))
    baseline_results.append(
        evaluate_model_predictions(
            test_df, predicted, "PM2.5", "3. Simple Weather Ridge"
        )
    )
    return pd.DataFrame(baseline_results)
