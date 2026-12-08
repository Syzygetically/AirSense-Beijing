"""Train and persist one stacking ensemble for each pollutant."""

import gc
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
import xgboost as xgb

from .preprocessing import POLLUTANTS


def train_ensembles(
    train_df,
    val_df,
    model_features,
    parameters,
    models_dir,
    pollutants=POLLUTANTS,
    histgbm_iterations=800,
    xgboost_estimators=1000,
    catboost_iterations=1000,
    n_jobs=-1,
):
    """Fit base regressors on training targets and Ridge on validation.

    Test targets are not used here. Iteration/thread overrides allow small
    verification runs; defaults match the original ensemble training.
    """
    # Ensemble training
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    weights = []
    for pollutant in pollutants:
        print(f"\n--- Training Stacking Ensemble for {pollutant} ---")
        train_valid = (
            train_df[f"valid_{pollutant}"].to_numpy()
            & train_df[f"target_{pollutant}"].notna().to_numpy()
        )
        val_valid = (
            val_df[f"valid_{pollutant}"].to_numpy()
            & val_df[f"target_{pollutant}"].notna().to_numpy()
        )
        train_features = train_df.loc[train_valid, model_features]
        train_targets = train_df.loc[train_valid, f"target_{pollutant}"]
        val_features = val_df.loc[val_valid, model_features]
        val_targets = val_df.loc[val_valid, f"target_{pollutant}"]

        # 1. HistGradientBoosting
        histgbm = HistGradientBoostingRegressor(
            **parameters["histgbm"],
            max_iter=histgbm_iterations,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=35,
            random_state=42,
        )
        histgbm.fit(train_features, train_targets)
        val_histgbm = np.clip(histgbm.predict(val_features), 0, None)

        # 2. XGBoost
        xgboost = xgb.XGBRegressor(
            **parameters["xgboost"],
            n_estimators=xgboost_estimators,
            tree_method="hist",
            early_stopping_rounds=40,
            random_state=42,
            n_jobs=n_jobs,
        )
        xgboost.fit(
            train_features,
            train_targets,
            eval_set=[(val_features, val_targets)],
            verbose=False,
        )
        val_xgboost = np.clip(xgboost.predict(val_features), 0, None)

        # 3. CatBoost
        catboost = CatBoostRegressor(
            iterations=catboost_iterations,
            learning_rate=0.06,
            depth=7,
            random_seed=42,
            thread_count=n_jobs,
            verbose=False,
            allow_writing_files=False,
        )
        catboost.fit(
            train_features,
            train_targets,
            eval_set=(val_features, val_targets),
            early_stopping_rounds=40,
            verbose=False,
        )
        val_catboost = np.clip(catboost.predict(val_features), 0, None)

        # 4. Level-1 Meta-Learner: Non-Negative Ridge Regression
        meta_features = np.column_stack(
            [val_histgbm, val_xgboost, val_catboost]
        )
        ridge = Ridge(alpha=100.0, positive=True)
        ridge.fit(meta_features, val_targets)
        print(
            "Ridge Blender Weights (HistGBM, XGB, CatBoost): "
            f"{np.round(ridge.coef_, 3)}"
        )

        # Save trained models for this pollutant immediately to disk
        bundle = {
            "hgb": histgbm,
            "xgb": xgboost,
            "cat": catboost,
            "ridge": ridge,
            "features": list(model_features),
        }
        if isinstance(train_df["station"].dtype, pd.CategoricalDtype):
            bundle["station_categories"] = list(
                train_df["station"].cat.categories
            )
        joblib.dump(bundle, models_dir / f"stack_{pollutant}.joblib")
        weights.append(
            {
                "Pollutant": pollutant,
                "HistGBM": ridge.coef_[0],
                "XGBoost": ridge.coef_[1],
                "CatBoost": ridge.coef_[2],
                "Intercept": ridge.intercept_,
            }
        )
        del train_features, val_features, bundle
        del histgbm, xgboost, catboost, ridge
        gc.collect()
    return pd.DataFrame(weights)
