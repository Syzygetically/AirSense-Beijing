"""Stacked-model skill on the test half-year, by pollutant and lead.

"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from airsense.features.aqi import DEFAULT_STANDARD, aqi, category
from airsense.stack.contract import HORIZONS, POLLUTANTS, TIMEZONE, model_aqi
from airsense.stack.dataset import PREDICTIONS_CSV, valid_column

# ug/m3: hourly PM2.5 above this is "heavily polluted" or worse
HEAVY_PM25 = 150.0
POOLED = "all"


def read_test_predictions(team_dir: Path) -> pd.DataFrame:
    """The notebook's saved test predictions.

    Adds ``issue_time`` and the target ``time``, both tz-aware.
    """
    table = pd.read_csv(team_dir / PREDICTIONS_CSV).rename(
        columns={"datetime": "issue_time"}
    )
    issue = pd.to_datetime(table["issue_time"])
    table["issue_time"] = issue.dt.tz_localize(TIMEZONE)
    table["time"] = (
        issue + pd.to_timedelta(table["horizon"], unit="h")
    ).dt.tz_localize(TIMEZONE)
    table["station"] = table["station"].astype(str)
    for pollutant in POLLUTANTS:
        table[valid_column(pollutant)] = table[valid_column(pollutant)].astype(
            bool
        )
    return table


def _error_stats(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    err = pred - true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "n": len(err),
    }


def _by_lead(horizon: np.ndarray, rows: np.ndarray, fn: Any) -> dict[str, Any]:
    out: dict[str, Any] = {POOLED: fn(rows)}
    for lead in HORIZONS:
        sub = rows & (horizon == lead)
        if sub.any():
            out[str(lead)] = fn(sub)
    return out


def pollutant_skill(
    table: pd.DataFrame, pollutant: str, at_issue: np.ndarray
) -> dict[str, Any]:
    """MAE, RMSE, bias and count per lead time on genuine readings.

    Adds the persistence MAE and the skill against it (1 - MAE /
    persistence MAE) where both exist.
    """
    pred = table[f"pred_{pollutant}"].to_numpy(dtype="float64")
    true = table[f"true_{pollutant}"].to_numpy(dtype="float64")
    horizon = table["horizon"].to_numpy()
    scored = (
        table[valid_column(pollutant)].to_numpy()
        & ~np.isnan(true)
        & ~np.isnan(pred)
    )
    both = scored & ~np.isnan(at_issue)

    def stats(rows: np.ndarray) -> dict[str, float]:
        out = _error_stats(pred[rows], true[rows])
        common = rows & both
        if common.any():
            persistence = float(
                np.mean(np.abs(at_issue[common] - true[common]))
            )
            model = float(np.mean(np.abs(pred[common] - true[common])))
            out["persistence_mae"] = persistence
            out["skill"] = (
                1.0 - model / persistence if persistence > 0 else float("nan")
            )
        out["mean_observed"] = float(np.mean(true[rows]))
        return out

    return _by_lead(horizon, scored, stats)


def aqi_skill(table: pd.DataFrame) -> dict[str, Any]:
    """AQI error and category agreement per lead time on genuine rows.

    ``app`` follows the app's standard, ``notebook`` the notebook's AQI.
    """
    flags = [table[valid_column(p)].to_numpy(dtype=bool) for p in POLLUTANTS]
    present = [table[f"true_{p}"].notna().to_numpy() for p in POLLUTANTS]
    genuine = np.column_stack([*flags, *present]).all(axis=1)
    horizon = table["horizon"].to_numpy()
    pred = {
        p: table[f"pred_{p}"].to_numpy(dtype="float64") for p in POLLUTANTS
    }
    true = {
        p: table[f"true_{p}"].to_numpy(dtype="float64") for p in POLLUTANTS
    }
    app_pred, _ = aqi(pred)
    app_true, _ = aqi(true)
    nb_pred = model_aqi(pd.DataFrame(pred))
    nb_true = model_aqi(pd.DataFrame(true))

    def tables(p: np.ndarray, t: np.ndarray) -> dict[str, Any]:
        cat_p = category(p)["level"].to_numpy(dtype="int64")
        cat_t = category(t)["level"].to_numpy(dtype="int64")
        usable = genuine & ~np.isnan(p) & ~np.isnan(t)

        def stats(rows: np.ndarray) -> dict[str, float]:
            out = _error_stats(p[rows], t[rows])
            out["category_exact"] = float(np.mean(cat_p[rows] == cat_t[rows]))
            out["category_within_one"] = float(
                np.mean(np.abs(cat_p[rows] - cat_t[rows]) <= 1)
            )
            return out

        return _by_lead(horizon, usable, stats)

    notebook_name = "notebook AQI feature (HJ 633-2012 tables, no rounding)"
    return {
        "app": {"standard": DEFAULT_STANDARD, **tables(app_pred, app_true)},
        "notebook": {"standard": notebook_name, **tables(nb_pred, nb_true)},
    }


def heavy_event_skill(
    table: pd.DataFrame, threshold: float = HEAVY_PM25
) -> dict[str, Any]:
    """Recall and precision of PM2.5 above ``threshold`` per lead."""
    pred = table["pred_PM2.5"].to_numpy(dtype="float64")
    true = table["true_PM2.5"].to_numpy(dtype="float64")
    horizon = table["horizon"].to_numpy()
    scored = (
        table[valid_column("PM2.5")].to_numpy()
        & ~np.isnan(true)
        & ~np.isnan(pred)
    )

    def stats(rows: np.ndarray) -> dict[str, float]:
        event, alarm = true[rows] > threshold, pred[rows] > threshold
        hits = float(np.sum(event & alarm))
        return {
            "recall": hits / float(event.sum())
            if event.any()
            else float("nan"),
            "precision": hits / float(alarm.sum())
            if alarm.any()
            else float("nan"),
            "events": int(event.sum()),
            "n": int(rows.sum()),
        }

    return {"threshold_ugm3": threshold, **_by_lead(horizon, scored, stats)}


def values_at_issue(
    table: pd.DataFrame, master: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Each pollutant's table value at the issue time of every row."""
    indexed = master.set_index(["station", "time"])[list(POLLUTANTS)]
    keys = pd.MultiIndex.from_arrays([table["station"], table["issue_time"]])
    looked_up = indexed.reindex(keys)
    return {p: looked_up[p].to_numpy(dtype="float64") for p in POLLUTANTS}


def _rounded(obj: Any, digits: int = 4) -> Any:
    if isinstance(obj, dict):
        return {k: _rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, float):
        return None if np.isnan(obj) else round(obj, digits)
    return obj


def skill_tables(table: pd.DataFrame, master: pd.DataFrame) -> dict[str, Any]:
    """Accuracy tables quoted by the model card, chatbot and report."""
    at_issue = values_at_issue(table, master)
    local = table["time"].dt.tz_convert(TIMEZONE)
    out: dict[str, Any] = {
        "source": f"{PREDICTIONS_CSV} (written by the notebook)",
        "period": [
            local.min().strftime("%Y-%m-%d %H:%M"),
            local.max().strftime("%Y-%m-%d %H:%M"),
        ],
        "rows": len(table),
        "scoring": (
            "genuine sensor readings only; "
            "weather at the target hour as later observed"
        ),
        "pollutants": {
            p: pollutant_skill(table, p, at_issue[p]) for p in POLLUTANTS
        },
        "aqi": aqi_skill(table),
        "pm25_heavy": heavy_event_skill(table),
    }
    rounded: dict[str, Any] = _rounded(out)
    return rounded
