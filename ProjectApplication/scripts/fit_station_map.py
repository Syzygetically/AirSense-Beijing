"""
The stacked models read station weather at the target hour. A live
forecast has no station measurements for the future, only numerical
weather prediction, which `airsense.app.bias` first maps onto the ERA5
distribution. This script fits the second stage: for each station, the
curve from ERA5 at the station's grid point (``data/raw/era5``) to that
station's own measurements in the cleaned table, on the training
years (target times before 1 March 2016). The later year is held out to
report the bias before and after mapping.


"""

from __future__ import annotations

import numpy as np
import pandas as pd

from airsense.app.bias import STATION_VARIABLES, fit_station_map
from airsense.config import get_settings, load_data_spec
from airsense.data.era5 import load_era5
from airsense.stack.dataset import load_master


def main() -> None:
    settings, spec = get_settings(), load_data_spec()
    master = load_master(settings.team_master_path)
    era5 = load_era5(settings.data_dir, spec.stations)
    era5["station"] = era5["station"].astype(str)
    keep = ["time", "station", *STATION_VARIABLES.values()]
    observed = master[["time", "station", "split", *STATION_VARIABLES]].rename(
        columns=STATION_VARIABLES
    )
    pair = era5[keep].merge(
        observed, on=["time", "station"], suffixes=("", "_obs"), validate="1:1"
    )
    reanalysis = pair[keep]
    stations = pair[["time", "station"]].join(
        pair[[f"{v}_obs" for v in STATION_VARIABLES.values()]].rename(
            columns=lambda c: c.removesuffix("_obs")
        )
    )
    fit = (pair["split"] == "train").to_numpy()
    station_map = fit_station_map(
        reanalysis[fit].reset_index(drop=True),
        stations[fit].reset_index(drop=True),
        meta={
            "fit_period": (
                "target times before 2016-03-01 "
            ),
            "source": (
                "ERA5 via Open-Meteo at the station grid points "
                "vs the cleaned table"
            ),
            "n_rows": int(fit.sum()),
        },
    )
    path = station_map.save(settings.external_dir / "station_quantiles.json")

    held = ~fit
    mapped = station_map.apply(reanalysis[held].reset_index(drop=True))
    truth = stations[held].reset_index(drop=True)
    raw = reanalysis[held].reset_index(drop=True)
    rows = []
    for obs_name, variable in STATION_VARIABLES.items():
        a = raw[variable].to_numpy(dtype="float64")
        b = mapped[variable].to_numpy(dtype="float64")
        t = truth[variable].to_numpy(dtype="float64")
        ok = ~np.isnan(a) & ~np.isnan(t)
        per_station = (
            pd.DataFrame(
                {
                    "s": raw["station"][ok],
                    "before": (a - t)[ok],
                    "after": (b - t)[ok],
                }
            )
            .groupby("s")[["before", "after"]]
            .mean()
        )
        error_before, error_after = a[ok] - t[ok], b[ok] - t[ok]
        rows.append(
            {
                "variable": obs_name,
                "bias_before": np.mean(error_before),
                "bias_after": np.mean(error_after),
                "rmse_before": np.sqrt(np.mean(error_before**2)),
                "rmse_after": np.sqrt(np.mean(error_after**2)),
                "worst_station_before": per_station["before"].abs().max(),
                "worst_station_after": per_station["after"].abs().max(),
            }
        )
    print(f"wrote {path}")
    print("Held-out year (Mar 2016 - Feb 2017), ERA5 minus station:")
    print(pd.DataFrame(rows).set_index("variable").round(2).to_string())


if __name__ == "__main__":
    main()
