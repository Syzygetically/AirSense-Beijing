"""Build a Beijing base image and plot station wind profiles."""

from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np

from .stations import BEIJING_STATIONS


# --- Helper Function: Transform wind components into compass angles ---
def uv_to_degrees(u, v):
    wd_rad = np.arctan2(u, v)
    wd_deg = np.degrees(wd_rad)
    return (wd_deg + 180) % 360


def plot_station_wind_map(
    df,
    background_path,
    output_path,
    target_pollutant="PM2.5",
    stations=None,
    show=True,
):
    """Overlay the original station wind roses on a local background image."""
    master_df = df.copy()
    beijing_stations = BEIJING_STATIONS if stations is None else stations
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Create figure configured for 16:9 PowerPoint widescreen layouts
    fig, ax_main = plt.subplots(figsize=(12, 12))
    bg_img = plt.imread(background_path)
    ax_main.imshow(
        bg_img,
        extent=[116.17, 116.7, 39.85, 40.35],
        aspect="auto",
        alpha=0.6,
        zorder=0,
    )

    # SLIGHTLY WIDENED BOUNDARIES: Gives tight urban clusters more room to
    # separate
    ax_main.set_xlim(116.17, 116.7)
    ax_main.set_ylim(39.85, 40.35)

    ax_main.set_xlabel("Longitude (°E)", fontsize=11, fontweight="bold")
    ax_main.set_ylabel("Latitude (°N)", fontsize=11, fontweight="bold")
    ax_main.set_title(
        f"Wind Effect on {target_pollutant} concentration across Beijing",
        fontsize=15,
        fontweight="bold",
        pad=15,
    )
    ax_main.grid(True, linestyle="--", alpha=0.4, zorder=0)

    # Set up the color normalization profile based on your full dataset scale
    norm = plt.Normalize(
        vmin=master_df[target_pollutant].quantile(0.1),
        vmax=master_df[target_pollutant].quantile(0.9),
    )

    # PLACE COLORBAR FIRST AT THE BOTTOM: Prevents horizontal axis compression
    # warping
    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=norm)
    sm.set_array([])
    cb = fig.colorbar(
        sm,
        ax=ax_main,
        orientation="horizontal",
        pad=0.08,
        shrink=0.5,
        aspect=30,
    )
    cb.set_label(
        f"Median {target_pollutant} Concentration (μg/m³)",
        fontsize=11,
        fontweight="bold",
    )

    # Draw the background station coordinate dots first
    for station_id, info in beijing_stations.items():
        ax_main.plot(info["lon"], info["lat"], "ko", markersize=4, zorder=5)

    # CRITICAL STEP: Draw the canvas layout once to finalize the axis bounding
    # boxes
    plt.draw()

    # Now loop through and place the mini windroses safely using finalized
    # layout pixels
    for station_id, info in beijing_stations.items():
        lon, lat = info["lon"], info["lat"]

        station_df = master_df[master_df["station"] == station_id].dropna(
            subset=["U", "V", target_pollutant]
        )
        if len(station_df) == 0:
            continue

        wind_directions = uv_to_degrees(
            station_df["U"].values, station_df["V"].values
        )
        pollutant_vals = station_df[target_pollutant].values

        bins = np.arange(0, 361, 45)
        bin_indices = np.digitize(wind_directions, bins) - 1
        bin_indices[bin_indices == 8] = 0

        median_pollution_per_dir = np.zeros(8)
        for b in range(8):
            mask = bin_indices == b
            if np.sum(mask) >= 5:
                median_pollution_per_dir[b] = np.median(pollutant_vals[mask])

        # FIXED LOGIC: Convert the true (lon, lat) data coordinate point
        # straight to figure pixel percentages
        trans = ax_main.transData.transform((lon, lat))
        fig_x, fig_y = fig.transFigure.inverted().transform(trans)

        # ADJUSTED SIZE: Sized down from 0.11 to 0.065 to eliminate urban
        # center overlaps completely
        size = 0.045

        # Generate the sub-axes using the guaranteed absolute pixel anchor
        # position
        ax_mini = fig.add_axes(
            [fig_x - size / 2, fig_y - size / 2, size, size],
            projection="polar",
        )
        ax_mini.set_theta_direction(-1)
        ax_mini.set_theta_zero_location("N")

        angles = np.deg2rad(np.arange(0, 360, 45))
        widths = np.deg2rad(40)
        colors = plt.cm.YlOrRd(norm(median_pollution_per_dir))

        ax_mini.bar(
            angles,
            median_pollution_per_dir,
            width=widths,
            bottom=0.0,
            color=colors,
            edgecolor="black",
            linewidth=0.4,
            alpha=0.85,
        )

        ax_mini.set_yticklabels([])
        ax_mini.set_xticklabels([])
        ax_mini.grid(True, linestyle=":", alpha=0.5)

        # Clean text placement directly underneath the corresponding windrose
        # frame
        ax_main.text(
            lon + (-0.01 if station_id in ["Guanyuan"] else 0),
            lat
            + (
                -0.023
                if station_id in ["Wanshouxigong", "Tiantan", "Dongsi"]
                else 0.033
            ),
            info["name"],
            fontsize=11.5,
            color="#3F3807",
            weight="bold",
            ha="center",
            va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=0.5),
        )

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()

    return fig


def create_map_background(map_path, output_path):
    """Render the local OSM XML; normally the existing PNG can be reused."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Some messing around with the map for wind effects

    # 1. Parse the XML file
    print("Parsing your downloaded map file...")
    tree = ET.parse(map_path)
    root = tree.getroot()

    # 2. Build a dictionary of all nodes (points) with their lat/lon
    nodes = {}
    for node in root.findall("node"):
        node_id = node.get("id")
        lat = float(node.get("lat"))
        lon = float(node.get("lon"))
        nodes[node_id] = (lon, lat)

    # 3. Setup the plot
    fig, ax = plt.subplots(figsize=(12, 12))

    # 4. Loop through ways (roads/lines) and plot them
    print("Drawing roads...")
    for way in root.findall("way"):
        x_coords = []
        y_coords = []

        # Gather coordinates for this street segment
        for nd in way.findall("nd"):
            ref = nd.get("ref")
            if ref in nodes:
                lon, lat = nodes[ref]
                x_coords.append(lon)
                y_coords.append(lat)

        # Draw the line if it contains points
        if x_coords:
            ax.plot(x_coords, y_coords, color="black", linewidth=0.5)

    # 5. Crop the map to your exact requested bounding box boundaries
    ax.set_xlim(116.17, 116.7)
    ax.set_ylim(39.85, 40.35)

    # Hide axes lines and text for a clean look
    ax.axis("off")

    # 6. Save as PNG
    plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
    print("Success! Map saved as beijing_from_file.png")

    plt.close(fig)
    return output_path
