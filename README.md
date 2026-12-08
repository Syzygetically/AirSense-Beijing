# AirSense Beijing

AirSense Beijing predicts PM2.5, PM10, SO2, NO2, CO and O3 concentrations at 12 Beijing monitoring stations, 1–24 hours ahead. Each pollutant has a separate stacking ensemble combining HistGradientBoosting, XGBoost and CatBoost through a Ridge blender with non-negative coefficients. AQI is calculated from the predicted concentrations rather than trained as a separate model.

Developers: Marko Rasshchupkin; Esteban Ruiz Montiel; Tianxing Li.

## Project files

The following paths are relative to the project root. `Models_new/` and `Preprocessing_new/` contain generated artifacts and may need to be regenerated if they are not included in your download.

| Path | Contents |
| --- | --- |
| `AirSense_new.ipynb` | Six-part notebook orchestrating the pipeline and displaying results. |
| `airsense/` | Reusable Python modules for preprocessing, feature engineering, training, evaluation and visualization. |
| `configs/original_selected_params.json` | Fixed HistGradientBoosting and XGBoost parameters used by the notebook by default. |
| `Station_data/` | The 12 original station CSV files from UCI. |
| `open-meteo.csv` | Supplementary historical weather export used by the pipeline. |
| `beijing_from_file.png` | Background image for station-map visualizations. |
| `Models_new/` | Six trained `stack_<pollutant>.joblib` bundles, each containing three base models, the Ridge blender and feature metadata. |
| `Preprocessing_new/` | Cleaned data, forecasting samples, parameter selections, predictions, metrics and plots. |
| `MODEL_CARD.md` | Model documentation. |

The main library modules are:

| Modules | Purpose |
| --- | --- |
| `stations.py`, `weather.py` | Station coordinates, spatial weights and weather loading. |
| `preprocessing.py`, `imputation.py` | Merge station files, capture validity masks and fill missing inputs. |
| `features.py`, `aqi.py` | Build temporal, weather and multi-horizon features; calculate derived AQI. |
| `baselines.py`, `model_selection.py`, `tuning.py` | Baselines, weather-feature ablation, model-input preparation and Optuna searches. |
| `ensembles.py` | Train and save the six pollutant ensembles. |
| `evaluation.py`, `metrics.py`, `performance.py` | Predict, calculate metrics and export the historical forecast example. |
| `plots.py`, `eda.py`, `maps.py`, `diagnostics.py` | Model diagnostics, exploratory plots, maps and preprocessing checks. |

## Data

Download the [UCI Beijing Multi-Site Air Quality dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) and place the 12 extracted station CSV files directly inside `Station_data/`. The dataset contains 420,768 hourly station records from March 2013 through February 2017; all six pollutant concentrations, including CO, are in µg/m³.

Keep the project's `open-meteo.csv` at the root. It supplies historical weather for 40.0° N, 116.5° E in Asia/Shanghai time (UTC+8), including humidity, radiation, boundary layer height and cloud cover. An arbitrary replacement export may have different variables or coverage; the exact underlying product of the existing export remains to be confirmed.

## Environment setup

The project runs in a Python Jupyter environment and uses NumPy, pandas, scikit-learn, XGBoost, CatBoost, Optuna, joblib, Matplotlib and seaborn. Open AirSense_new.ipynb in VS Code or Jupyter, select an environment with these dependencies installed, and run it from the project root.

## Run training and evaluation

Run the six notebook cells in order in the same kernel:

| Part | Action |
| --- | --- |
| 1 — Setup and Data Loading | Import library functions, calculate station weights and load supplementary weather. |
| 2 — Data Cleaning and Preprocessing | Merge station files, save original target-validity masks and fill missing inputs. |
| 3 — Feature Engineering | Generate base features and the 1–24-hour forecasting dataset. |
| 4 — Baseline Evaluation and Model Selection | Evaluate baselines and weather ablation, run two Optuna searches and save selected parameters. |
| 5 — Final Model Training and Evaluation | Train six ensembles, evaluate them, generate diagnostics and export a historical forecast example. |
| 6 — Exploratory Data Analysis and Visualization | Generate station, seasonal, weather and spatial analyses. |

In Part 4, `n_trials = 10` runs ten trials each for HistGradientBoosting and XGBoost on PM2.5. `use_tuned_params = False` selects the fixed configuration in `configs/original_selected_params.json`, even though the searches still run; change it to `True` to use the new search results. The selected settings are reused across pollutants and saved to `Preprocessing_new/best_optuna_params.json`.

For a new training run, keep `retrain_models = True` in Part 5. The three base models use maximum iteration counts of 800, 1,000 and 1,000 with early stopping; the Ridge blender uses `alpha=100` and is fitted on validation predictions. Each pollutant bundle is saved after its ensemble finishes. A full run can take several hours and writes a multi-gigabyte forecasting CSV; allow sufficient memory, disk space and runtime. Re-running training replaces the corresponding model files.

Splits are assigned by forecast target time: March 2013–February 2016 for training, March–August 2016 for validation and September 2016–February 2017 for testing. Original validity masks exclude imputed pollutant targets from training and evaluation; imputed values may remain as inputs.

## Evaluate saved models

After running Parts 1–4 in the same kernel, set retrain_models = False in Part 5 to evaluate the saved ensembles without retraining. All six model bundles must be present in Models_new/; predictions and evaluation results are saved to Preprocessing_new/.

## Outputs and results

Important files in `Preprocessing_new/` include:

| File | Contents |
| --- | --- |
| `valid_target_mask.csv` | Original pollutant-observation validity flags. |
| `forecast_df.csv` | Multi-horizon feature and target dataset. |
| `baseline_metrics.csv`, `era5_ablation_metrics.csv` | Baseline and weather-ablation results. |
| `optuna_search_results.json`, `best_optuna_params.json` | Newly searched parameters and the parameters selected for final training. |
| `blender_weights.csv` | Ridge coefficients and intercepts for the six ensembles. |
| `test_predictions_stack.csv`, `ensemble_metrics_summary.csv` | Test predictions and MAE/RMSE for base models, ensembles and derived AQI. |
| `final_diagnostics_summary.png`, `pm25_*_metrics.csv` | PM2.5 diagnostics by horizon, station, season and severity. |
| `percentage_metrics.csv`, `category_metrics.json` | Normalized errors, baseline skill comparisons and AQI category metrics. |
| `airsense_ui_sample_24h_forecast.csv` | Historical 24-hour example issued at 2016-12-20 08:00; this is not a live forecast. |
| `eda_figures/` | Exploratory figures and summary tables from Part 6. |

The saved reorganized-pipeline evaluation reports:

| Target | Ensemble MAE | Ensemble RMSE |
| --- | ---: | ---: |
| PM2.5 | 31.39 | 51.41 |
| PM10 | 39.01 | 62.65 |
| SO2 | 5.19 | 9.48 |
| NO2 | 14.36 | 20.01 |
| CO | 527.42 | 824.63 |
| O3 | 12.13 | 18.70 |
| Derived AQI | 35.33 | 53.28 |

Concentration errors are in µg/m³; AQI errors are in index units. The PM2.5 MAE baselines are persistence 50.77, historical climatology 71.73 and simple weather Ridge 44.51. Persistence uses a slightly different valid sample count, so this comparison is not strictly paired. New searches or changed configurations may produce different results.
