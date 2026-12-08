"""Summarize horizon, station, seasonal and user-facing test metrics."""

from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import POLLUTANTS


def summarize_pm25(predictions):
    """Return filtered PM2.5 rows and the four original diagnostic tables."""
    # Filter to valid ground-truth PM2.5 rows
    valid = (
        predictions["valid_PM2.5"].astype(bool)
        & predictions["true_PM2.5"].notna()
    )
    evaluated = predictions.loc[valid].copy()
    evaluated["abs_err"] = np.abs(
        evaluated["true_PM2.5"] - evaluated["pred_PM2.5"]
    )
    evaluated["sq_err"] = (
        evaluated["true_PM2.5"] - evaluated["pred_PM2.5"]
    ) ** 2
    # Reconstruct target timestamp (issue_time + horizon) using .dt accessor
    # on Series
    target_time = pd.Series(evaluated.index, index=evaluated.index) + (
        pd.to_timedelta(evaluated["horizon"], unit="h")
    )
    evaluated["target_month"] = target_time.dt.month
    evaluated["regime"] = np.where(
        evaluated["target_month"].isin([12, 1, 2]),
        "Winter Heating Haze (Dec-Feb)",
        "Autumn Transition (Sep-Nov)",
    )
    # Performance by forecast horizon
    horizon = (
        evaluated.groupby("horizon")
        .agg(
            MAE=("abs_err", "mean"),
            RMSE=("sq_err", lambda values: np.sqrt(values.mean())),
            Mean_True=("true_PM2.5", "mean"),
            Count=("abs_err", "count"),
        )
        .round(2)
    )
    # Performance by monitoring station
    station = (
        evaluated.groupby("station")
        .agg(
            MAE=("abs_err", "mean"),
            RMSE=("sq_err", lambda values: np.sqrt(values.mean())),
            Mean_True_PM25=("true_PM2.5", "mean"),
            Mean_Pred_PM25=("pred_PM2.5", "mean"),
            N_Valid=("abs_err", "count"),
        )
        .sort_values("MAE")
        .round(2)
    )
    # Performance by seasonal regime and sever pollution events
    regime = (
        evaluated.groupby("regime")
        .agg(
            MAE=("abs_err", "mean"),
            RMSE=("sq_err", lambda values: np.sqrt(values.mean())),
            Mean_True_PM25=("true_PM2.5", "mean"),
            N_Valid=("abs_err", "count"),
        )
        .round(2)
    )
    evaluated["severity"] = pd.cut(
        evaluated["true_PM2.5"],
        bins=[-1, 35, 75, 150, 2000],
        labels=[
            "Good (<=35)",
            "Moderate (35-75)",
            "Polluted (75-150)",
            "Severe Haze (>150)",
        ],
    )
    severity = (
        evaluated.groupby("severity", observed=False)
        .agg(
            MAE=("abs_err", "mean"),
            RMSE=("sq_err", lambda values: np.sqrt(values.mean())),
            Mean_True=("true_PM2.5", "mean"),
            Mean_Pred=("pred_PM2.5", "mean"),
            N_Valid=("abs_err", "count"),
        )
        .round(2)
    )
    return evaluated, {
        "horizon": horizon,
        "station": station,
        "regime": regime,
        "severity": severity,
    }


def percentage_metrics(predictions, summary, baseline_summary):
    """Calculate nMAE and skill using the actual Part 4 persistence results.

    Replace the old manually entered MAE constants. Baseline and ensemble
    coverage can differ; report these row counts rather than assuming a
    paired comparison. Negative skill is formatted with its actual sign.
    """
    # 1. Compute Normalized MAE (%) and Skill Score (%) vs. Cell 10
    # Persistence Baselines
    persistence = baseline_summary.loc[
        baseline_summary["Model"] == "1. Persistence (y_t)"
    ].set_index("Pollutant")
    stacked = summary.loc[summary["Model"] == "Stacking Ensemble (Ridge)"]
    rows = []
    for _, result in stacked.iterrows():
        pollutant = result["Pollutant"]
        valid = (
            predictions[f"valid_{pollutant}"].astype(bool)
            & predictions[f"true_{pollutant}"].notna()
        )
        mean_value = predictions.loc[valid, f"true_{pollutant}"].mean()
        baseline = persistence.loc[pollutant]
        nmae = result["MAE"] / mean_value * 100 if mean_value else np.nan
        skill = (
            (1 - result["MAE"] / baseline["MAE"]) * 100
            if baseline["MAE"]
            else np.nan
        )
        rows.append(
            {
                "Target": pollutant,
                "MAE": result["MAE"],
                "Mean_Observed": round(mean_value, 1),
                "Relative_Error_nMAE (%)": round(nmae, 1),
                "Skill_vs_Persistence (%)": f"{skill:+.1f}%",
                "Ensemble_N_Valid": int(result["N_Valid"]),
                "Persistence_N_Valid": int(baseline["N_Valid"]),
            }
        )
    return pd.DataFrame(rows)


def health_category_metrics(predictions):
    """Return original category/threshold percentages for the derived index.

    These are research-index metrics, not proof of official AQI compliance.
    """
    # 2. AQI Health Category Accuracy (Official HJ 633 Brackets)
    all_valid = predictions[
        [f"valid_{pollutant}" for pollutant in POLLUTANTS]
    ].all(axis=1)
    evaluated = predictions.loc[all_valid].copy()
    bins = [-1, 50, 100, 150, 200, 300, 1000]
    labels = [0, 1, 2, 3, 4, 5]
    # 0=Good, 1=Moderate, 2=Light, 3=Moderate+, 4=Heavy, 5=Severe
    actual = pd.cut(evaluated["true_AQI"], bins=bins, labels=labels).astype(
        int
    )
    predicted = pd.cut(evaluated["pred_AQI"], bins=bins, labels=labels).astype(
        int
    )
    severe = evaluated["true_PM2.5"] > 150
    return {
        "Exact AQI Category Match (%)": (actual == predicted).mean() * 100,
        "Within 1 AQI Health Bracket (%)": (
            np.abs(actual - predicted) <= 1
        ).mean()
        * 100,
        "Severe Smog Recall (%)": (
            evaluated.loc[severe, "pred_PM2.5"] > 150
        ).mean()
        * 100,
        "N_Valid": int(all_valid.sum()),
    }


def export_forecast_example(
    predictions, path, issue_time="2016-12-20 08:00:00"
):
    """Save a historical forecast sample, including evaluation truth fields."""
    # 3. Export a sample 24-hour forecast across all 12 stations for the
    # AirSense Beijing UI
    sample = predictions.loc[
        predictions.index == pd.Timestamp(issue_time)
    ].copy()
    if sample.empty:
        raise ValueError(
            f"No forecast rows for example issue time {issue_time}"
        )
    sample["target_time"] = sample.index + pd.to_timedelta(
        sample["horizon"], unit="h"
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(path, index=True)
    return sample
