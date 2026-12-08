# AirSense Beijing Model Card

## 1. Model Details

| Field | Description |
| --- | --- |
| Model name | AirSense Beijing Stacking Ensemble |
| Model type | Supervised multi-horizon regression |
| Targets | PM2.5, PM10, SO2, NO2, CO and O3 concentrations |
| Forecast horizons | 1-24 hours ahead |
| Developers | Marko Rasshchupkin Esteban Ruiz Montiel Tianxing Li |
| Release date | Dec 2026 |

One card covers the six independently trained pollutant ensembles, which share their data pipeline and model architecture. Each ensemble combines HistGradientBoosting, XGBoost and CatBoost predictions through a non-negative Ridge blender. AQI is calculated from predicted concentrations; it is not a seventh trained model.


## 2. Intended Use

**Primary use:** research and course evaluation of station-level hourly pollution forecasting in Beijing, including comparisons across pollutants, forecast horizons, stations and pollution conditions.

**Intended users:** the project team, course evaluators and researchers studying environmental time-series prediction.

**Out-of-scope uses:** official health alerts, regulatory decisions, individual exposure estimates, predictions for unrepresented locations and claims of present-day or cross-city accuracy.

## 3. Model/Data Description

Data: The UCI Beijing Multi-Site Air Quality dataset contains 420,768 hourly records from 12 stations between March 2013 and February 2017, including six pollutants and local weather measurements. An Open-Meteo historical export supplies additional atmospheric variables and weather fallback values.

Preprocessing: Missing values are filled using limited station-wise forward filling, spatial inverse-distance weighting, and training-period historical averages or supplementary weather, depending on the variable. Wind direction and speed are converted into U/V components.

Target validity: Original pollutant-validity masks are recorded before filling, so only originally observed pollutant values are used as training and evaluation targets. Filled values may still be used as input features.

Features: Inputs include pollutant and AQI history, station identity and coordinates, forecast horizon, calendar features, and target-time historical weather with derived atmospheric features.

Architecture: Each of the six pollutants has a separate stacking ensemble containing HistGradientBoosting, XGBoost and CatBoost. A Ridge regression model with non-negative coefficients combines their predictions and is fitted using validation predictions.

## 4. Training and Evaluation
Training Procedure: Models use chronological training (March 2013–February 2016), validation (March–August 2016) and test (September 2016–February 2017) splits. HistGradientBoosting, XGBoost and CatBoost use maximum iteration counts of 800, 1,000 and 1,000 with early stopping; the Ridge blender uses alpha=100 and non-negative coefficients.

Evaluation Metrics: MAE and RMSE are calculated using originally observed pollutant targets, with AQI reconstructed from the six pollutant predictions. Saved test results show PM2.5 MAE/RMSE of 31.39/51.41 µg/m³ and AQI MAE/RMSE of 35.33/53.28.

Baseline Comparison: Baselines include persistence and historical climatology for all six pollutants, plus a simple weather-based Ridge model for PM2.5. Their PM2.5 MAE values are 50.77, 71.73 and 44.51, respectively, compared with 31.39 for stacking; persistence uses a slightly different valid sample count.

Training Environment: Training runs locally in a VS Code Jupyter notebook on Windows 11, using an Intel Core i5-13500HX CPU and approximately 16 GB RAM. The environment uses Python 3.14.7, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, XGBoost 3.4.1, CatBoost 1.2.10 and Optuna 5.1.0; the training code uses CPU execution.


## 5. Ethical Considerations

Fairness and bias: Monitoring-station coverage may not represent every neighborhood or exposure condition. Uneven errors by station, season and severity can disadvantage poorly represented locations or conditions.

Privacy: Inputs are environmental measurements, station information and weather variables, without personal-level records in the described pipeline. 

Security and harms: Stale, corrupted or missing sensor/weather feeds can produce misleading outputs. Operational inputs should be validated, and serialized joblib models should be loaded only from trusted sources. Severe-event underprediction could lead users to underestimate pollution.

## 6. Limitations and Recommendations

Historical/geographic scope: data end in February 2017 and cover only 12 Beijing stations. Present-day emissions, other cities and unobserved locations may differ.

Missing-data imputation: Missing values are filled using forward filling, spatial weighting, historical averages or supplementary weather data. These estimates may differ from actual conditions and introduce uncertainty into input features.

## 7. Additional Information

References:

1. Chen, S. (2017). *Beijing Multi-Site Air Quality* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G). The dataset is distributed under CC BY 4.0; retain appropriate attribution.
2. Open-Meteo. [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) and [terms/data attribution](https://open-meteo.com/en/terms). Exact export-product attribution remains to be completed. Data licensing and API-service conditions should be distinguished.
3. Mitchell, M., et al. (2019). *Model Cards for Model Reporting*. [arXiv:1810.03993](https://arxiv.org/abs/1810.03993).

contact:

