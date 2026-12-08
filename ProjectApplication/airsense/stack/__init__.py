"""The stacked forecaster: contract, bundles, archive and skill.

For each pollutant, the notebook blends HistGradientBoosting,
XGBoost and CatBoost with a non-negative ridge. This package serves the
saved models unchanged for lead times of 1 to 24 h.
"""
