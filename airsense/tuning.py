"""Run PM2.5 hyperparameter searches and save parameter dictionaries."""

import json
from pathlib import Path

import numpy as np
import optuna
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
import xgboost as xgb


def tune_models(
    train_df,
    val_df,
    model_features,
    n_trials=10,
    sample_size=350000,
    histgbm_iterations=600,
    xgboost_estimators=700,
):
    """Return best searched parameters for HistGBM and XGBoost.

    Search ranges, validation objective and sampling match the notebook.
    Fit XGBoost once per trial instead of repeating the identical fit. The
    Optuna sampler is unseeded, as in the original, so searches can differ.
    Iteration/sample overrides support small verification runs.
    """
    # Optuna tuning on pm2.5
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train_valid = (
        train_df["valid_PM2.5"].to_numpy()
        & train_df["target_PM2.5"].notna().to_numpy()
    )
    val_valid = (
        val_df["valid_PM2.5"].to_numpy()
        & val_df["target_PM2.5"].notna().to_numpy()
    )
    if not train_valid.any() or not val_valid.any():
        raise ValueError(
            "Tuning requires valid PM2.5 training/validation rows"
        )
    train_sample = train_df.loc[train_valid].sample(
        n=min(sample_size, int(train_valid.sum())), random_state=42
    )
    train_features = train_sample[model_features]
    train_targets = train_sample["target_PM2.5"]
    val_features = val_df.loc[val_valid, model_features]
    val_targets = val_df.loc[val_valid, "target_PM2.5"]

    # HISTGBM version
    def tune_histgbm(trial):
        params = {
            "max_iter": histgbm_iterations,
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.1, log=True
            ),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 31, 127),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 30, 150),
            "l2_regularization": trial.suggest_float(
                "l2_regularization", 1e-2, 10.0, log=True
            ),
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 25,
            "random_state": 42,
        }
        model = HistGradientBoostingRegressor(**params)
        model.fit(train_features, train_targets)
        predictions = np.clip(model.predict(val_features), 0, None)
        return root_mean_squared_error(val_targets, predictions)

    study_histgbm = optuna.create_study(direction="minimize")
    study_histgbm.optimize(tune_histgbm, n_trials=n_trials)

    # XGBOOST version
    def tune_xgb(trial):
        params = {
            "n_estimators": xgboost_estimators,
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.1, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 5, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 15, 100),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-2, 10.0, log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-2, 10.0, log=True
            ),
            "tree_method": "hist",
            "early_stopping_rounds": 30,
            "random_state": 42,
            "n_jobs": -1,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(
            train_features,
            train_targets,
            eval_set=[(val_features, val_targets)],
            verbose=False,
        )
        predictions = np.clip(model.predict(val_features), 0, None)
        return root_mean_squared_error(val_targets, predictions)

    study_xgb = optuna.create_study(direction="minimize")
    study_xgb.optimize(tune_xgb, n_trials=n_trials)
    return {
        "histgbm": study_histgbm.best_params,
        "xgboost": study_xgb.best_params,
    }


def save_parameters(parameters, path):
    """Save a parameter dictionary as an indented JSON file."""
    # Save everything
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(parameters, indent=4) + "\n", encoding="utf-8")


def load_parameters(path):
    """Read the selected parameter dictionary without running a search."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
