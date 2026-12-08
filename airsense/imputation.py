"""Spatial imputation and rolling guardrails from the research notebook."""

import numpy as np
import pandas as pd


# Spatial imputation function
def spatial_idw_impute(df, cols, weights_df):
    """Estimate missing values using other stations at the same timestamp.

    Return candidate values in the original row order. This function does not
    replace observations; callers choose which missing entries to fill.
    """
    imputed = pd.DataFrame(index=df.index, columns=cols, dtype=float)
    for col in cols:
        pivoted = df.pivot(columns="station", values=col)
        # Reindex weights to match pivot columns
        weights = weights_df.loc[pivoted.columns, pivoted.columns].to_numpy()
        values = pivoted.to_numpy()
        valid = ~np.isnan(values)
        numerator = np.nan_to_num(values, nan=0.0) @ weights
        denominator = valid.astype(float) @ weights
        with np.errstate(divide="ignore", invalid="ignore"):
            estimates = np.where(
                denominator > 0, numerator / denominator, np.nan
            )

        # Map back to original MultiIndex/long format
        candidates = pd.DataFrame(
            estimates, index=pivoted.index, columns=pivoted.columns
        ).stack(future_stack=True)
        candidates.index.names = [df.index.name, "station"]
        row_keys = df.set_index("station", append=True).index
        imputed[col] = row_keys.map(candidates)
    return imputed


# Guardrail function
def apply_adaptive_guardrail(df, raw_imputed_df, pollutants, buffer=0.2, x=7):
    """Reject candidates outside the trailing x-row range plus a buffer.

    Keep the original notebook's formula and argument names. In particular,
    the buffer uses the signed local mean; behavior for negative weather or
    wind values needs a separate algorithm review. Sort by station and time
    before calling. Each station is expected to have hourly records.
    """
    # min_periods=1 ensures we get a window boundary even if some neighboring
    # hours are NaN
    rolling = df.groupby("station")[pollutants].rolling(
        window=x, center=False, min_periods=1
    )
    local_min = rolling.min().reset_index(level=0, drop=True)
    local_max = rolling.max().reset_index(level=0, drop=True)
    local_mean = rolling.mean().reset_index(level=0, drop=True)
    # 2. Define the adaptive boundaries
    lower_bound = local_min - buffer * local_mean
    upper_bound = local_max + buffer * local_mean
    # 3. Create a mask: True if the imputed value sits within safe boundaries
    is_safe = (raw_imputed_df >= lower_bound) & (raw_imputed_df <= upper_bound)
    # 4. Only accept the imputation if it passed the guardrail safety check
    return raw_imputed_df.where(is_safe, np.nan)
