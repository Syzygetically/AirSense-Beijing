"""Beijing monitoring station locations and distance weights."""

import numpy as np
import pandas as pd

# Station locations
BEIJING_STATIONS = {
    "Aotizhongxin": {"lat": 39.982, "lon": 116.397, "name": "Aotizhongxin"},
    "Changping": {"lat": 40.217, "lon": 116.23, "name": "Changping"},
    "Dingling": {"lat": 40.3002, "lon": 116.2325, "name": "Dingling"},
    "Dongsi": {"lat": 39.9386, "lon": 116.435, "name": "Dongsi"},
    "Guanyuan": {"lat": 39.9374, "lon": 116.3694, "name": "Guanyuan"},
    "Gucheng": {"lat": 39.9135, "lon": 116.1956, "name": "Gucheng"},
    "Huairou": {"lat": 40.3084, "lon": 116.647, "name": "Huairou"},
    "Nongzhanguan": {"lat": 39.947, "lon": 116.4703, "name": "Nongzhanguan"},
    "Shunyi": {"lat": 40.177, "lon": 116.6643, "name": "Shunyi"},
    "Tiantan": {"lat": 39.888, "lon": 116.4173, "name": "Tiantan"},
    "Wanliu": {"lat": 39.987, "lon": 116.287, "name": "Wanliu"},
    "Wanshouxigong": {"lat": 39.91, "lon": 116.36, "name": "Wanshouxigong"},
}


# Precompute pairwise Haversine distances (in km) and inverse-distance weights
def compute_station_weights(stations_df, power=2):
    """Return inverse-distance station weights with a zero diagonal."""
    coords = np.radians(stations_df[["lat", "lon"]].values)
    dlat = coords[:, 0:1] - coords[:, 0:1].T
    dlon = coords[:, 1:2] - coords[:, 1:2].T
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(coords[:, 0:1])
        * np.cos(coords[:, 0:1].T)
        * np.sin(dlon / 2.0) ** 2
    )
    dist_km = 6371.0 * 2 * np.arcsin(np.sqrt(a))
    # Avoid division by zero on diagonal; set self-weight to 0 so only
    # neighbors contribute
    with np.errstate(divide="ignore"):
        weights = 1.0 / dist_km**power
    np.fill_diagonal(weights, 0.0)
    return pd.DataFrame(
        weights, index=stations_df.index, columns=stations_df.index
    )
