"""Exploratory analysis and plotting from original notebook blocks 33-42.

Keep original analysis and presentation variants, comments and figure styles.
Exploratory associations do not establish pollution sources or causation.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .maps import create_map_background, plot_station_wind_map
from .preprocessing import POLLUTANTS


def _finish_figure(figure, output_dir, filename, show):
    """Save an optional PNG and display the figure when requested."""
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return figure


def plot_station_pollution(df, output_dir=None, show=True):
    """Run the corresponding original EDA block on a private copy."""
    master_df = df.copy()
    pollutants = list(POLLUTANTS)
    figures = []
    # Spatial polution mapping
    # Understand how bad the air is in different districts
    # Because meaybe we will assign weights based on this
    pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    station_summary = master_df.groupby("station")[pollutants].median()

    # Some table to help
    print("--- Median Pollution Levels by Station (Ranked by PM2.5) ---")

    # Normalize the data
    station_normalized = (station_summary - station_summary.min()) / (
        station_summary.max() - station_summary.min()
    )

    # Simple heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        station_normalized,
        # Drops the true, unscaled numbers inside the boxes
        annot=station_summary,
        # Formats numbers to one decimal place
        fmt=".1f",
        # Yellow-Orange-Red color gradient (hotter = dirtier)
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={
            "label": "Relative Pollution Severity (0 = Best, 1 = Worst)"
        },
    )
    plt.title("Air quality by stations", fontsize=14, pad=15)
    plt.xlabel("Pollutant Type", fontsize=12)
    plt.ylabel("Monitoring Station", fontsize=12)
    plt.tight_layout()
    figures.append(
        _finish_figure(plt.gcf(), output_dir, "station_pollution.png", show)
    )
    return {"figures": figures, "tables": {"station_summary": station_summary}}


def plot_daily_seasonal_cycles(df, output_dir=None, show=True):
    """Run the corresponding original EDA block on a private copy."""
    master_df = df.copy()
    pollutants = list(POLLUTANTS)
    figures = []
    # Daily and seasonal cycle histograms
    master_df["hour"] = master_df.index.hour
    master_df["month"] = master_df.index.month
    sns.set_theme(style="whitegrid")

    # Hourly patterns
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True)
    axes = axes.flatten()

    for i, col in enumerate(pollutants):
        hourly_trend = master_df.groupby("hour")[col].mean().reset_index()

        sns.lineplot(
            data=hourly_trend,
            x="hour",
            y=col,
            ax=axes[i],
            color="teal",
            linewidth=2.5,
            marker="o",
        )
        axes[i].set_title(f"Hourly {col} Trend", fontsize=12, weight="bold")
        axes[i].set_xlabel("Hour of Day (0-23)")
        axes[i].set_ylabel("Concentration")
        # Labels every 4 hours for neatness
        axes[i].set_xticks(range(0, 24, 4))

    plt.suptitle("Diurnal (Daily) Cycles", fontsize=16, weight="bold", y=0.98)
    plt.tight_layout()
    figures.append(
        _finish_figure(plt.gcf(), output_dir, "daily_cycles.png", show)
    )
    plt.close()
    print("\n")

    # Monthly patterns
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True)
    axes = axes.flatten()

    # Dictionary to map numbers to clean short month names for the x-axis
    month_labels = {
        1: "Jan",
        2: "Feb",
        3: "Mar",
        4: "Apr",
        5: "May",
        6: "Jun",
        7: "Jul",
        8: "Aug",
        9: "Sep",
        10: "Oct",
        11: "Nov",
        12: "Dec",
    }

    for i, col in enumerate(pollutants):
        monthly_trend = master_df.groupby("month")[col].mean().reset_index()

        sns.lineplot(
            data=monthly_trend,
            x="month",
            y=col,
            ax=axes[i],
            color="crimson",
            linewidth=2.5,
            marker="s",
        )
        axes[i].set_title(f"Seasonal {col} Trend", fontsize=12, weight="bold")
        axes[i].set_xlabel("Month of Year")
        axes[i].set_ylabel("Concentration")
        axes[i].set_xticks(range(1, 13))
        axes[i].set_xticklabels([month_labels[m] for m in range(1, 13)])

    plt.suptitle(
        "Seasonal (Monthly) Trends", fontsize=16, weight="bold", y=0.98
    )
    plt.tight_layout()
    figures.append(
        _finish_figure(plt.gcf(), output_dir, "seasonal_cycles.png", show)
    )
    master_df = master_df.drop(columns=["hour", "month"])
    ####################
    # Maybe do a yearly one later
    return {"figures": figures, "tables": {}}


def plot_presentation_cycles(df, output_dir=None, show=True):
    """Run the corresponding original EDA block on a private copy."""
    master_df = df.copy()
    pollutants = list(POLLUTANTS)
    figures = []

    # Apply an elegant, minimalist base theme
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.edgecolor": "#e0e0e0",
            "grid.color": "#f0f0f0",
            "xtick.color": "#4a4a4a",
            "ytick.color": "#4a4a4a",
            "text.color": "#2c3e50",
        },
    )

    # Feature engineering
    master_df["hour"] = master_df.index.hour
    master_df["month"] = master_df.index.month

    # ==========================================
    # 1. DIURNAL (DAILY) CYCLES
    # ==========================================
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, col in enumerate(pollutants):
        ax = axes[i]
        hourly_trend = master_df.groupby("hour")[col].mean().reset_index()

        # Smooth line with subtle area shading underneath
        sns.lineplot(
            data=hourly_trend,
            x="hour",
            y=col,
            ax=ax,
            color="#008080",
            linewidth=2.5,
            marker="o",
            markersize=5,
        )
        ax.fill_between(
            hourly_trend["hour"],
            hourly_trend[col],
            color="#008080",
            alpha=0.08,
        )

        # Clean typography & layout formatting
        ax.set_title(f"{col} Concentration", fontsize=12, weight="600", pad=12)
        ax.set_xlabel("Hour of Day", fontsize=10, color="#555555")
        ax.set_ylabel("Avg Concentration", fontsize=10, color="#555555")

        # Structured x-ticks
        ax.set_xticks(range(0, 24, 4))
        ax.set_xlim(0, 23)

        # DYNAMIC Y-LIMIT ADJUSTMENT: Custom 10% safety buffer
        ymin, ymax = hourly_trend[col].min(), hourly_trend[col].max()
        y_range = ymax - ymin if ymax != ymin else 1.0
        ax.set_ylim(max(0, ymin - (y_range * 0.1)), ymax + (y_range * 0.1))

        # Desaturate layout elements
        sns.despine(ax=ax, left=True, bottom=False)

    # Clean up any unused subplots if len(pollutants) < 6
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(
        "Diurnal (Daily) Cycles",
        fontsize=16,
        weight="bold",
        y=0.98,
        color="#1a252f",
    )
    plt.tight_layout()
    figures.append(
        _finish_figure(
            plt.gcf(), output_dir, "daily_cycles_presentation.png", show
        )
    )
    plt.close()

    # ==========================================
    # 2. SEASONAL (MONTHLY) TRENDS
    # ==========================================
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    month_labels = {
        1: "Jan",
        2: "Feb",
        3: "Mar",
        4: "Apr",
        5: "May",
        6: "Jun",
        7: "Jul",
        8: "Aug",
        9: "Sep",
        10: "Oct",
        11: "Nov",
        12: "Dec",
    }

    for i, col in enumerate(pollutants):
        ax = axes[i]
        monthly_trend = master_df.groupby("month")[col].mean().reset_index()

        # Smooth line with subtle seasonal area shading
        sns.lineplot(
            data=monthly_trend,
            x="month",
            y=col,
            ax=ax,
            color="#dc143c",
            linewidth=2.5,
            marker="s",
            markersize=5,
        )
        ax.fill_between(
            monthly_trend["month"],
            monthly_trend[col],
            color="#dc143c",
            alpha=0.06,
        )

        # Clean typography & layout formatting
        ax.set_title(
            f"{col} Seasonal Pattern", fontsize=12, weight="600", pad=12
        )
        ax.set_xlabel("Month of Year", fontsize=10, color="#555555")
        ax.set_ylabel("Avg Concentration", fontsize=10, color="#555555")

        # Exact category alignment
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels([month_labels[m] for m in range(1, 13)])
        ax.set_xlim(1, 12)

        # DYNAMIC Y-LIMIT ADJUSTMENT: Custom 10% safety buffer
        ymin, ymax = monthly_trend[col].min(), monthly_trend[col].max()
        y_range = ymax - ymin if ymax != ymin else 1.0
        ax.set_ylim(max(0, ymin - (y_range * 0.1)), ymax + (y_range * 0.1))

        # Desaturate layout elements
        sns.despine(ax=ax, left=True, bottom=False)

    # Clean up any unused subplots if len(pollutants) < 6
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(
        "Seasonal (Monthly) Trends",
        fontsize=16,
        weight="bold",
        y=0.98,
        color="#1a252f",
    )
    plt.tight_layout()
    figures.append(
        _finish_figure(
            plt.gcf(), output_dir, "seasonal_cycles_presentation.png", show
        )
    )
    plt.close()

    # Cleanup temporary feature columns
    master_df = master_df.drop(columns=["hour", "month"])

    return {"figures": figures, "tables": {}}


def plot_long_term_trends(df, output_dir=None, show=True):
    """Run the corresponding original EDA block on a private copy."""
    master_df = df.copy()
    pollutants = list(POLLUTANTS)
    figures = []
    # Assumption that the pollution improves with each year
    # Let's test

    # Set a sophisticated, modern minimalist theme
    sns.set_theme(
        style="white",
        rc={
            "axes.edgecolor": "#dcdcdc",
            "axes.linewidth": 0.8,
            "grid.color": "#f7f7f7",
            "grid.linestyle": "-",
            "text.color": "#222222",
            "font.family": "sans-serif",
        },
    )

    # Refined editorial color palette
    colors = ["#c0392b", "#d35400", "#7f8c8d", "#27ae60", "#2c3e50", "#9b59b6"]

    # 1. Compute the city-wide hourly average baseline
    city_hourly_pollutants = master_df.groupby(master_df.index)[
        pollutants
    ].mean()

    # 2. Apply a 30-day rolling mean to smooth out short-term weather noise
    rolling_trends = (
        city_hourly_pollutants[pollutants]
        .rolling(window=720, center=True, min_periods=100)
        .mean()
    )

    # 3. Create a structurally comfortable 3x2 grid
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), facecolor="#fafafa")
    axes = axes.flatten()

    for i, col in enumerate(pollutants):
        ax = axes[i]
        # Matching background color
        ax.set_facecolor("#fafafa")

        # Isolate valid data for trend calculations
        valid_data = rolling_trends[col].dropna()
        x_dates = valid_data.index
        y_values = valid_data.values

        # --- MATHEMATICAL TREND LINE (LINE OF BEST FIT) ---
        # Convert dates to numeric format for numpy's polyfit
        x_numeric = mdates.date2num(x_dates)
        slope, intercept = np.polyfit(x_numeric, y_values, 1)
        trend_line = slope * x_numeric + intercept

        # Extract data series
        monthly_points = city_hourly_pollutants[col].resample("ME").mean()

        # Fancy Component 1: Add a subtle filled gradient under the trend line
        # for structural weight
        ax.fill_between(
            rolling_trends.index,
            rolling_trends[col],
            color=colors[i],
            alpha=0.04,
        )

        # Fancy Component 2: Lightly overlay historical monthly markers
        ax.scatter(
            monthly_points.index,
            monthly_points.values,
            color=colors[i],
            s=8,
            alpha=0.25,
            edgecolors="none",
        )

        # Fancy Component 3: Draw a crisp, high-contrast primary trajectory
        # line
        sns.lineplot(
            data=rolling_trends,
            x=rolling_trends.index,
            y=col,
            ax=ax,
            color=colors[i],
            linewidth=1.6,
            zorder=3,
        )

        # Dynamic y-limit calculation with a clean 6% breathing room buffer
        ymin, ymax = rolling_trends[col].min(), rolling_trends[col].max()
        y_range = ymax - ymin if ymax != ymin else 1.0
        ax.set_ylim(max(0, ymin - (y_range * 0.06)), ymax + (y_range * 0.06))

        # Asymmetric styling: Keep only clean horizontal gridlines to eliminate
        # visual jail-bars
        ax.grid(True, axis="y", color="#ebebeb", linewidth=0.8, zorder=1)
        ax.grid(False, axis="x")

        # Title treatments and labels
        ax.set_title(
            f"• {col} Trajectory",
            fontsize=13,
            weight="700",
            color="#2c3e50",
            loc="left",
            pad=10,
        )
        ax.set_ylabel(
            "Concentration", fontsize=10, weight="500", color="#555555"
        )
        ax.tick_params(
            axis="both", which="major", labelsize=10, colors="#444444"
        )

        # Beautiful date tick management
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        # Plot the Dashed Trend Line
        ax.plot(
            x_dates,
            trend_line,
            color="#301C07",
            linewidth=1.8,
            linestyle="--",
            zorder=4,
            label="Overall Trend",
        )

        # Despine aggressively for a modern open look
        sns.despine(ax=ax, top=True, right=True, left=True, bottom=False)

    # Apply a clean shared axis layout to the bottom row only
    axes[4].set_xlabel(
        "Timeline Overview",
        fontsize=11,
        weight="600",
        color="#2c3e50",
        labelpad=12,
    )
    axes[5].set_xlabel(
        "Timeline Overview",
        fontsize=11,
        weight="600",
        color="#2c3e50",
        labelpad=12,
    )

    # Keep year text perfectly horizontal and centered under ticks
    fig.autofmt_xdate(rotation=0, ha="center")

    # Presentation title typography block
    plt.suptitle(
        "Air Pollution Trend Across Record Duration",
        fontsize=16,
        weight="bold",
        color="#1a252f",
        y=0.98,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    figures.append(
        _finish_figure(plt.gcf(), output_dir, "long_term_trends.png", show)
    )
    plt.close()

    return {
        "figures": figures,
        "tables": {
            "city_hourly_pollutants": city_hourly_pollutants,
            "rolling_trends": rolling_trends,
        },
    }


def plot_wind_profiles(df, output_dir=None, show=True):
    """Run the corresponding original EDA block on a private copy."""
    master_df = df.copy()
    pollutants = list(POLLUTANTS)
    figures = []
    # Plot the effects of wind direction and speed on polutants
    # Density plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), sharex=True, sharey=True)
    axes = axes.flatten()
    for i, col in enumerate(pollutants):
        # Drop rows where wind vectors or the target pollutant are missing
        clean_data = master_df[["U", "V", col]].dropna()

        # Generate a Hexbin plot
        hb = axes[i].hexbin(
            clean_data["U"],
            clean_data["V"],
            C=clean_data[col],
            # Use median to avoid outliers skewing pockets
            reduce_C_function=np.median,
            gridsize=25,
            cmap="YlOrRd",
            mincnt=5,
        )
        cb = fig.colorbar(hb, ax=axes[i], orientation="vertical", pad=0.02)
        cb.set_label("Median Concentration", fontsize=10)

        # Add crosshair in the middle
        axes[i].axhline(
            0, color="black", linestyle="--", linewidth=0.8, alpha=0.5
        )
        axes[i].axvline(
            0, color="black", linestyle="--", linewidth=0.8, alpha=0.5
        )

        # Title and axis styling
        axes[i].set_title(
            f"Wind Transport Profile for {col}", fontsize=12, weight="bold"
        )
        # Keeps the wind circle perfectly uniform
        axes[i].set_aspect("equal")

    # Set global axis labels for the shared edges
    fig.text(
        0.5,
        0.02,
        "West to East Wind Component (U)  [Positive = Wind from West]",
        ha="center",
        fontsize=13,
    )
    fig.text(
        0.02,
        0.5,
        "South to North Wind Component (V)  [Positive = Wind from South]",
        va="center",
        rotation="vertical",
        fontsize=13,
    )

    plt.suptitle(
        "Wind effect on pollutants", fontsize=16, weight="bold", y=0.98
    )
    plt.tight_layout(rect=[0.03, 0.03, 0.97, 0.95])
    figures.append(
        _finish_figure(plt.gcf(), output_dir, "wind_profiles.png", show)
    )

    return {"figures": figures, "tables": {}}


def plot_weather_correlations(df, output_dir=None, show=True):
    """Run the corresponding original EDA block on a private copy."""
    master_df = df.copy()
    pollutants = list(POLLUTANTS)
    figures = []
    # Weather vs pollutant heatplot
    pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    weather_vars = ["TEMP", "PRES", "RAIN", "WSPM", "U", "V"]

    # Correlation matrix across these two distinct groups
    corr_matrix = master_df[weather_vars + pollutants].corr()
    filtered_corr = corr_matrix.loc[weather_vars, pollutants]

    # 2. Generate the heatmap visual
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        filtered_corr,
        # Show the exact correlation values (-1 to +1)
        annot=True,
        # Limit to 2 decimal places
        fmt=".2f",
        # Blue = Negative correlation, Red = Positive correlation
        cmap="coolwarm",
        # Force the scale to represent strict mathematical boundaries
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"label": "Pearson Correlation Coefficient (r)"},
    )

    plt.title(
        "Beijing Air Quality: Weather vs. Pollutant Interactions",
        fontsize=14,
        pad=15,
    )
    plt.xlabel("Pollutant Type", fontsize=12)
    plt.ylabel("Weather Variable", fontsize=12)
    plt.tight_layout()
    figures.append(
        _finish_figure(plt.gcf(), output_dir, "weather_correlations.png", show)
    )
    return {
        "figures": figures,
        "tables": {"weather_correlations": filtered_corr},
    }


def plot_weather_relationships(df, output_dir=None, show=True, weather=None):
    """Run the corresponding original EDA block on a private copy."""
    master_df = df.copy()
    pollutants = list(POLLUTANTS)
    figures = []
    # Boundary level effect on pollutants. take an hourly mean of every
    # station. just look at the general effect
    pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    city_hourly_pollutants = master_df.groupby(master_df.index)[
        pollutants
    ].mean()
    era5_justification_df = weather.join(city_hourly_pollutants, how="inner")

    plot_df = era5_justification_df[["era5_pbl"] + pollutants].copy()
    plot_df["bl_bin"] = pd.qcut(
        plot_df["era5_pbl"], q=15, labels=False, duplicates="drop"
    )
    bin_summary = plot_df.groupby("bl_bin").mean()

    # Subplots
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    axes = axes.flatten()

    for i, col in enumerate(pollutants):
        sns.lineplot(
            data=bin_summary,
            x="era5_pbl",
            y=col,
            ax=axes[i],
            color="indigo",
            linewidth=3,
            marker="o",
        )
        axes[i].set_title(
            f"{col} vs. Boundary Layer", fontsize=11, weight="bold"
        )
        axes[i].set_ylabel("City-Wide Mean")
        axes[i].set_xlabel("PBL Height (meters)")
        axes[i].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(
        "Slide 1: The Atmospheric Ceiling Effect\n"
        "How Sinking Planetary Boundary Layer (PBL) Heights "
        "Trap City Emissions",
        fontsize=14,
        weight="bold",
        y=0.98,
    )
    plt.tight_layout()
    figures.append(
        _finish_figure(plt.gcf(), output_dir, "boundary_layer.png", show)
    )

    # Ozone vs radiation&cloud cover
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    rad_df = era5_justification_df[["era5_radiation", "O3"]].copy()
    rad_df["rad_bin"] = pd.qcut(
        rad_df["era5_radiation"], q=15, labels=False, duplicates="drop"
    )
    bin_rad = rad_df.groupby("rad_bin").mean()

    sns.lineplot(
        data=bin_rad,
        x="era5_radiation",
        y="O3",
        ax=axes[0],
        color="crimson",
        linewidth=3,
        marker="s",
    )
    axes[0].set_title(
        "Solar Radiation as an Ozone Engine", fontsize=12, weight="bold"
    )
    axes[0].set_xlabel("Direct Solar Radiation (W/m²)")
    axes[0].set_ylabel("City-Wide Mean O3")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    cloud_df = era5_justification_df[["era5_cloud", "O3"]].copy()
    cloud_df["cloud_bin"] = pd.qcut(
        cloud_df["era5_cloud"], q=10, labels=False, duplicates="drop"
    )
    bin_cloud = cloud_df.groupby("cloud_bin").mean()

    sns.lineplot(
        data=bin_cloud,
        x="era5_cloud",
        y="O3",
        ax=axes[1],
        color="steelblue",
        linewidth=3,
        marker="v",
    )
    axes[1].set_title(
        "Cloud Cover Suppression Effects", fontsize=12, weight="bold"
    )
    axes[1].set_xlabel("Cloud Cover fraction (%)")
    axes[1].set_ylabel("City-Wide Mean O3")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(
        "Slide 2: Photochemical Smog Production Dynamics\n"
        "How Solar Conditions Control Ground-Level Ozone (O3) Concentrations",
        fontsize=14,
        weight="bold",
        y=0.98,
    )
    plt.tight_layout()
    figures.append(
        _finish_figure(plt.gcf(), output_dir, "ozone_weather.png", show)
    )
    return {
        "figures": figures,
        "tables": {
            "boundary_bins": bin_summary,
            "radiation_bins": bin_rad,
            "cloud_bins": bin_cloud,
        },
    }


def plot_presentation_weather(df, output_dir=None, show=True, tables=None):
    """Run the corresponding original EDA block on a private copy."""
    master_df = df.copy()
    pollutants = list(POLLUTANTS)
    figures = []
    bin_summary = tables["boundary_bins"]
    bin_rad = tables["radiation_bins"]
    bin_cloud = tables["cloud_bins"]
    # Presentation Palette Definition
    # Deep corporate charcoal/black
    brand_black = "#1a2530"
    # Matte presentation gold
    brand_gold = "#c5a059"
    # Soft underlying baseline grid
    grid_color = "#f2f2f2"

    # Establish clean, lightweight light theme
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.edgecolor": "#e0e0e0",
            "grid.color": grid_color,
            "xtick.color": brand_black,
            "ytick.color": brand_black,
            "text.color": brand_black,
        },
    )

    # ==========================================
    # SLIDE 1: ATMOSPHERIC CEILING EFFECT
    # ==========================================
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    axes = axes.flatten()

    for i, col in enumerate(pollutants):
        ax = axes[i]

        # Smooth line + clean gold accent shading underneath
        sns.lineplot(
            data=bin_summary,
            x="era5_pbl",
            y=col,
            ax=ax,
            color=brand_black,
            linewidth=2.5,
            marker="o",
            markersize=5,
        )
        ax.fill_between(
            bin_summary["era5_pbl"],
            bin_summary[col],
            color=brand_gold,
            alpha=0.12,
        )

        # Typographic configuration
        ax.set_title(f"{col} Trend Profile", fontsize=13, weight="bold", pad=5)
        ax.set_ylabel("City-Wide Mean", fontsize=9, color="#555555")
        ax.set_xlabel("PBL Height (meters)", fontsize=9, color="#555555")

        # Dynamic Y-limits with custom 8% safety padding
        ymin, ymax = bin_summary[col].min(), bin_summary[col].max()
        y_range = ymax - ymin if ymax != ymin else 1.0
        ax.set_ylim(max(0, ymin - (y_range * 0.08)), ymax + (y_range * 0.08))

        # Desaturate boundaries: Keep only clean horizontal grid lines
        ax.grid(True, axis="y", color=grid_color)
        ax.grid(False, axis="x")
        sns.despine(ax=ax, left=True, bottom=False)

    # Remove unused axes frames
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(
        "The Atmospheric Boundary Height Effect",
        fontsize=14,
        weight="bold",
        color=brand_black,
        y=0.98,
    )
    plt.tight_layout()
    figures.append(
        _finish_figure(
            plt.gcf(), output_dir, "boundary_layer_presentation.png", show
        )
    )
    plt.close()

    # ==========================================
    # SLIDE 2: OZONE DYNAMICS (RADIATION & CLOUD COVER)
    # ==========================================
    fig, axes = plt.subplots(2, 1, figsize=(4, 6))

    # Subplot 2.1: Solar Radiation vs O3
    sns.lineplot(
        data=bin_rad,
        x="era5_radiation",
        y="O3",
        ax=axes[0],
        color=brand_black,
        linewidth=2.5,
        marker="s",
    )
    axes[0].fill_between(
        bin_rad["era5_radiation"], bin_rad["O3"], color=brand_gold, alpha=0.12
    )
    axes[0].set_title(
        "Solar Radiation as an Ozone Engine", fontsize=13, weight="bold", pad=6
    )
    axes[0].set_xlabel("Direct Solar Radiation (W/m²)", fontsize=10)
    axes[0].set_ylabel("City-Wide Mean O3", fontsize=10)

    # Y-limits matching real data padding
    ymin, ymax = bin_rad["O3"].min(), bin_rad["O3"].max()
    y_range = ymax - ymin if ymax != ymin else 1.0
    axes[0].set_ylim(max(0, ymin - (y_range * 0.08)), ymax + (y_range * 0.08))

    axes[0].grid(True, axis="y", color=grid_color)
    axes[0].grid(False, axis="x")
    sns.despine(ax=axes[0], left=True, bottom=False)

    # Subplot 2.2: Cloud Cover vs O3
    sns.lineplot(
        data=bin_cloud,
        x="era5_cloud",
        y="O3",
        ax=axes[1],
        color=brand_black,
        linewidth=2.5,
        marker="v",
    )
    axes[1].fill_between(
        bin_cloud["era5_cloud"], bin_cloud["O3"], color=brand_gold, alpha=0.12
    )
    axes[1].set_title(
        "Cloud Cover Suppression Effects", fontsize=13, weight="bold", pad=6
    )
    axes[1].set_xlabel("Cloud Cover fraction (%)", fontsize=10)
    axes[1].set_ylabel("City-Wide Mean O3", fontsize=10)

    # Y-limits matching real data padding
    ymin, ymax = bin_cloud["O3"].min(), bin_cloud["O3"].max()
    y_range = ymax - ymin if ymax != ymin else 1.0
    axes[1].set_ylim(max(0, ymin - (y_range * 0.08)), ymax + (y_range * 0.08))

    axes[1].grid(True, axis="y", color=grid_color)
    axes[1].grid(False, axis="x")
    sns.despine(ax=axes[1], left=True, bottom=False)

    plt.suptitle(
        "Photochemical Smog Production Dynamics",
        fontsize=14,
        weight="bold",
        color=brand_black,
        y=0.98,
    )
    plt.tight_layout()
    figures.append(
        _finish_figure(
            plt.gcf(), output_dir, "ozone_weather_presentation.png", show
        )
    )
    plt.close()
    return {"figures": figures, "tables": {}}


def run_eda(
    df,
    weather,
    project_dir,
    output_dir,
    show=True,
    include_original_style=True,
):
    """Run the original EDA groups and return figures and numerical tables.

    Both original and presentation variants are retained by default. Use a
    pre-existing map image; build a new image from local XML only if absent.
    This does not run model training or modify the supplied observations.
    """
    project_dir = Path(project_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {"figures": [], "tables": {}}

    def collect(result):
        results["figures"].extend(result["figures"])
        results["tables"].update(result["tables"])

    collect(plot_station_pollution(df, output_dir, show))
    if include_original_style:
        collect(plot_daily_seasonal_cycles(df, output_dir, show))
    collect(plot_presentation_cycles(df, output_dir, show))
    collect(plot_long_term_trends(df, output_dir, show))
    collect(plot_wind_profiles(df, output_dir, show))

    background = project_dir / "beijing_from_file.png"
    if not background.is_file():
        background = output_dir / "beijing_base.png"
        if not background.is_file():
            create_map_background(project_dir / "map", background)
    figure = plot_station_wind_map(
        df, background, output_dir / "station_wind_map.png", show=show
    )
    results["figures"].append(figure)
    collect(plot_weather_correlations(df, output_dir, show))
    relationships = plot_weather_relationships(
        df,
        output_dir if include_original_style else None,
        show if include_original_style else False,
        weather=weather,
    )
    if include_original_style:
        collect(relationships)
    else:
        results["tables"].update(relationships["tables"])
        for figure in relationships["figures"]:
            plt.close(figure)
    collect(
        plot_presentation_weather(
            df, output_dir, show, tables=relationships["tables"]
        )
    )
    return results
