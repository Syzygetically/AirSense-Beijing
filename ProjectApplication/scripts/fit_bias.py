"""

Pulls the Open-Meteo archive (ERA5) and the Historical Forecast API
(``gfs_seamless``, the only model exposing ``boundary_layer_height``)
for the 12 station points over the overlap period, fits one quantile
curve per variable pooled over stations (``airsense.app.bias``), checks
the residual bias on held-out months 
and writes ``data/external/bias_quantiles.json`` (tracked, ~60 KB).

"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
import requests

from airsense.app.bias import fit_quantile_map, residual_stats
from airsense.config import get_settings
from airsense.data.era5 import (
    ARCHIVE_URL,
    FORECAST_ARCHIVE_URL,
    fetch_archive,
    station_coordinates,
)

log = logging.getLogger("fit_bias")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-10-31")
    parser.add_argument("--model", default="gfs_seamless")
    parser.add_argument(
        "--holdout-from",
        default="2026-05-01",
        help="rows from here check the fit",
    )
    parser.add_argument("--out", default="data/external/bias_quantiles.json")
    parser.add_argument(
        "--pause", type=float, default=3.0, help="seconds between requests"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = get_settings()
    coords = station_coordinates(settings.external_dir)
    era5_parts, fcst_parts = [], []
    with requests.Session() as session:
        for station, row in coords.iterrows():
            lat, lon = float(row["lat"]), float(row["lon"])
            era5, _ = fetch_archive(
                lat,
                lon,
                args.start,
                args.end,
                session=session,
                url=ARCHIVE_URL,
            )
            time.sleep(args.pause)
            fcst, _ = fetch_archive(
                lat,
                lon,
                args.start,
                args.end,
                session=session,
                url=FORECAST_ARCHIVE_URL,
                models=args.model,
            )
            time.sleep(args.pause)
            merged = era5.merge(fcst, on="time", suffixes=("_era5", "_fcst"))
            variables = [c for c in era5.columns if c != "time"]
            era5_parts.append(
                merged[["time", *[f"{v}_era5" for v in variables]]].rename(
                    columns={f"{v}_era5": v for v in variables}
                )
            )
            fcst_parts.append(
                merged[["time", *[f"{v}_fcst" for v in variables]]].rename(
                    columns={f"{v}_fcst": v for v in variables}
                )
            )
            log.info("%s: %d paired hours", station, len(merged))
    era5_all = pd.concat(era5_parts, ignore_index=True)
    fcst_all = pd.concat(fcst_parts, ignore_index=True)
    holdout = era5_all["time"] >= pd.Timestamp(
        args.holdout_from, tz="Asia/Shanghai"
    )

    meta = {
        "period": [args.start, args.end],
        "forecast_model": args.model,
        "stations": [str(s) for s in coords.index],
        "holdout_from": args.holdout_from,
    }
    check = fit_quantile_map(fcst_all[~holdout], era5_all[~holdout], meta=meta)
    held = residual_stats(fcst_all[holdout], era5_all[holdout], check)
    final = fit_quantile_map(fcst_all, era5_all, meta=meta)
    insample = residual_stats(fcst_all, era5_all, final)

    out = Path(args.out)
    final.save(out)
    print(f"Held-out check (fitted before {args.holdout_from}):")
    print(held.round(3).to_string())
    print("Final map, in-sample residuals:")
    print(insample.round(3).to_string())
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
