"""Plot the original PM2.5 four-panel diagnostic figure."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .performance import summarize_pm25


def plot_diagnostics(predictions, models_dir, output_path, show=True):
    """Save the original diagnostic panels and return figure and tables.

    Feature importance describes the XGBoost component, not the ensemble.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pm_eval, tables = summarize_pm25(predictions)
    horizon_stats = tables["horizon"]
    station_stats = tables["station"]
    # Diagnostic visualizations and feature importance

    bundle_pm = joblib.load(Path(models_dir) / "stack_PM2.5.joblib")
    xgb_pm = bundle_pm["xgb"]
    feat_names = bundle_pm["features"]

    imp_df = (
        pd.DataFrame(
            {"Feature": feat_names, "Importance": xgb_pm.feature_importances_}
        )
        .sort_values("Importance", ascending=False)
        .head(15)
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Plot A: Error Degradation Across Forecast Horizon (1h to 24h)
    axes[0, 0].plot(
        horizon_stats.index,
        horizon_stats["MAE"],
        marker="o",
        linewidth=2,
        label="Stacking MAE",
    )
    axes[0, 0].plot(
        horizon_stats.index,
        horizon_stats["RMSE"],
        marker="s",
        linewidth=2,
        linestyle="--",
        label="Stacking RMSE",
    )
    axes[0, 0].set_title(
        "PM2.5 Forecast Error vs. Horizon (1h to 24h Ahead)",
        fontsize=12,
        fontweight="bold",
    )
    axes[0, 0].set_xlabel("Forecast Horizon (Hours Ahead)")
    axes[0, 0].set_ylabel("Error (µg/m³)")
    axes[0, 0].set_xticks([1, 4, 8, 12, 16, 20, 24])
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # Plot B: MAE by Monitoring Station
    sns.barplot(
        data=station_stats.reset_index(),
        x="MAE",
        y="station",
        palette="viridis",
        ax=axes[0, 1],
        hue="station",
        legend=False,
    )
    axes[0, 1].set_title(
        "PM2.5 Test MAE Across 12 Beijing Stations",
        fontsize=12,
        fontweight="bold",
    )
    axes[0, 1].set_xlabel("MAE (µg/m³)")
    axes[0, 1].set_ylabel("")

    # Plot C: Top 15 Feature Importances (XGBoost Gain)
    sns.barplot(
        data=imp_df,
        x="Importance",
        y="Feature",
        palette="magma",
        ax=axes[1, 0],
        hue="Feature",
        legend=False,
    )
    axes[1, 0].set_title(
        "Top 15 Predictive Features for PM2.5 (XGBoost)",
        fontsize=12,
        fontweight="bold",
    )
    axes[1, 0].set_xlabel("Relative Gain Importance")
    axes[1, 0].set_ylabel("")

    # Plot D: Sample 24-Hour Winter Haze Episode Forecast (Dongsi, Dec 2016)
    sample_station = "Dongsi"
    st_sub = pm_eval[
        (pm_eval["station"] == sample_station)
        & (pm_eval.index >= "2016-12-18")
        & (pm_eval.index <= "2016-12-22")
    ]
    # Show 24-hour ahead forecasts (horizon == 24) aligned to their target
    # timestamps
    h24_sub = st_sub[st_sub["horizon"] == 24].copy()
    h24_target_time = h24_sub.index + pd.Timedelta(hours=24)

    axes[1, 1].plot(
        h24_target_time,
        h24_sub["true_PM2.5"],
        label="Actual Observed PM2.5",
        color="black",
        linewidth=2,
    )
    axes[1, 1].plot(
        h24_target_time,
        h24_sub["pred_PM2.5"],
        label="24h-Ahead Forecast (t+24)",
        color="#d95f02",
        linewidth=2,
        linestyle="--",
    )
    axes[1, 1].set_title(
        f"24-Hour Ahead Forecast Example: {sample_station} Winter Smog",
        fontsize=12,
        fontweight="bold",
    )
    axes[1, 1].set_ylabel("PM2.5 (µg/m³)")
    axes[1, 1].tick_params(axis="x", rotation=25)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    if show:
        plt.show()
    return fig, tables
