# AirSense Beijing Architecture and Next Steps

## Current Pipeline

`AirSense_new.ipynb` orchestrates reusable Python components in `airsense/`. UCI station measurements and an Open-Meteo historical weather export are processed into a multi-horizon dataset for predicting six pollutants 1–24 hours ahead.

```mermaid
flowchart TD
    A["UCI station CSV files"] --> C["Preprocessing and validity masks"]
    B["Open-Meteo historical weather"] --> C
    C --> D["Feature engineering and target-time splits"]
    B --> D
    D --> E["Baselines, ablation and parameter searches"]
    D --> F["Six pollutant ensembles"]
    E --> F["Selected parameters"]
    F --> G["Saved model bundles"]
    G --> H["Test predictions and derived AQI"]
    D --> H
    H --> I["Metrics, diagnostic plots and forecast CSV"]
```

Original pollutant-validity masks are recorded before missing values are filled and are used to select training and evaluated targets. Target timestamps determine chronological training, validation and test splits; the forecasting features include target-time historical weatheFuture work includes integrating recent station measurements and weather forecasts into a prediction service using the saved models. A dashboard could display station-level pollutant forecasts and derived AQI.

## Model Architecture

Each pollutant has an independent ensemble with HistGradientBoosting, XGBoost and CatBoost base regressors. A Ridge blender with non-negative coefficients combines their predictions; it is fitted on validation predictions rather than training predictions.

```mermaid
flowchart TD
    A["Input features"] --> B["HistGradientBoosting"]
    A --> C["XGBoost"]
    A --> D["CatBoost"]
    B --> E["Ridge blender"]
    C --> E
    D --> E
    E --> F["Pollutant concentration prediction"]
```
AirSense_new.ipynb orchestrates reusable Python components in airsense/. UCI station measurements and an Open-Meteo historical weather export are processed into a multi-horizon dataset for predicting six pollutants 1–24 hours ahead.
This structure is trained separately for PM2.5, PM10, SO2, NO2, CO and O3. AQI is calculated from the six predicted concentrations; it is not a seventh trained model.

## Implementation and Outputs

| Location | Responsibility |
| --- | --- |
| `AirSense_new.ipynb` | Run the six project stages and display results. |
| `airsense/preprocessing.py`, `airsense/imputation.py` | Merge observations, preserve target-validity masks and fill missing inputs. |
| `airsense/features.py` | Build calendar, location, pollution-history, weather and forecast-horizon features. |
| `airsense/baselines.py`, `airsense/model_selection.py`, `airsense/tuning.py` | Evaluate baselines and ablation, prepare model inputs and search parameters. |
| `configs/original_selected_params.json` | Fixed base-model parameters selected by default; newly searched parameters are optional. |
| `airsense/ensembles.py` | Train the six ensembles and save their bundles. |
| `airsense/evaluation.py`, `airsense/aqi.py`, `airsense/performance.py` | Generate predictions, derived AQI, metrics and the historical forecast export. |
| `airsense/plots.py`, `airsense/eda.py`, `airsense/maps.py` | Produce model diagnostics and exploratory visualizations. |
| `Models_new/` | Store one `stack_<pollutant>.joblib` bundle per pollutant. |
| `Preprocessing_new/` | Store processed data, parameters, evaluation tables, figures and forecast exports. |

Part 4 runs baseline evaluation, weather ablation and Optuna searches. With the notebook's default `use_tuned_params = False`, final training uses the fixed configuration rather than the newly searched parameters. Part 5 trains the ensembles when `retrain_models = True`, or loads saved bundles for evaluation when it is `False` and the required data and variables are available.

## Proposed Deployment

Future work includes integrating recent station measurements and weather forecasts into a prediction service using the saved models. A dashboard could display station-level pollutant forecasts and derived AQI.

## Next Steps

1. Replace target-time historical weather with forecasts available at issue time, rebuild dependent features and evaluate the revised pipeline.
2. Validate the derived AQI calculation, review missing-value filling and the signed-mean guardrail, and assess errors during severe pollution events.
3. Test on newer observations and use additional temporal validation before extending the models beyond the historical Beijing study.
4. Implement data ingestion and freshness checks, preserve feature ordering and station encoding, and integrate the saved models into a prediction service.
5. Connect the service to a dashboard and monitor errors by station, forecast horizon and pollution severity.

