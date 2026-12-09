<h1 align="center">AirSense Beijing</h1>

<p align="center">
  <b>Air quality and 1-24 h forecasts for Beijing's 12 monitoring stations</b><br>
  MEC E 594, University of Alberta<br>
  <sub>Marko Rasshchupkin, Tianxing Li, Esteban Ruiz Montiel</sub>
</p>

<p align="center">
  <img alt="Python 3.11-3.13" src="https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB?logo=python&logoColor=white">
  <img alt="Node.js 20.19+" src="https://img.shields.io/badge/Node.js-20.19%2B-5FA04E?logo=nodedotjs&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white">
  <img alt="TypeScript" src="https://img.shields.io/badge/TypeScript-explorer-3178C6?logo=typescript&logoColor=white">
</p>

<p align="center">
  <a href="#overview">Overview</a> | <a href="#how-it-works">How it works</a> | <a href="#project-structure">Structure</a> | <a href="#setup">Setup</a> | <a href="#run">Run</a> | <a href="#ethical-considerations">Ethics</a> | <a href="#limitations-and-recommendations">Limitations</a> | <a href="#additional-information">More info</a>
</p>

---

## Overview

This folder holds the web application of AirSense Beijing: a Python backend and a web explorer that shows Beijing's 12 air-quality monitoring stations on a 3D globe and a 2D map. The forecasting models are built elsewhere in this repository and described in the [root README](../README.md); this file covers only the application.

| Mode | What it shows | Data source | Backend |
| :-- | :-- | :-- | :-: |
| **History** | The 2013-2017 record hour by hour, with the forecasts made 3 h and 24 h before | UCI record, as static files | Not needed |
| **Test** | March 2017 to February 2018, forecasts against measured values | quotsoft.net archive and ERA5, as static files | Not needed |
| **Live** | Current values and a 1-24 h forecast of six pollutants | Open-Meteo and WAQI, through the backend | Needed |
| **Chat** | Answers about the stations, the forecasts and the record | Claude (Anthropic API) with the backend's data | Needed |

On the map, station markers carry the values, a color field smooths them inside the city boundary, and wind arrows and particles show the flow. Colors follow China's AQI standard HJ 633-2026, and all times are Beijing time (UTC+8).

## How it works

```mermaid
flowchart LR
    subgraph built ["Built once: airsense export, airsense backtest"]
        uci["UCI record<br>2013-2017"]
        arc["quotsoft.net archive<br>2017-2018 readings"]
        era5["Open-Meteo archive<br>ERA5 weather"]
    end
    subgraph fetched ["Fetched on request, kept 10 min"]
        om["Open-Meteo<br>CAMS air quality, GFS weather"]
        waqi["WAQI<br>station readings"]
    end
    models["models/stack<br>six model files"]
    files["web/public/data<br>History and Test files"]
    api["Backend<br>FastAPI, port 8000"]
    claude["Anthropic API<br>Claude"]
    maps["OpenFreeMap, OpenStreetMap<br>basemaps"]
    web["Web explorer<br>port 5173"]

    uci --> files
    arc --> files
    era5 --> files
    models --> files
    om --> api
    waqi --> api
    models --> api
    api <-->|"chat questions"| claude
    files -->|"History, Test"| web
    api -->|"/now, /forecast, /chat"| web
    maps --> web
```

- **History and Test** read static JSON files that `airsense export` and `airsense backtest` build once. The explorer loads them directly, so these modes work without the backend.
- **Live**: the backend fetches CAMS air quality and the GFS weather forecast from Open-Meteo and, with a token, each station's latest reading from WAQI. It keeps them for 10 minutes, maps the GFS weather onto ERA5 (`bias.py`), runs the six model files and answers `/now` and `/forecast`.
- **Chat**: the backend sends each question to Claude with six data tools (station now, city ranking, wind, live forecast, historical context, historical day). Claude calls the tools it needs and the answer streams back to the panel.

A Live request, step by step:

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as Backend
    participant O as Open-Meteo
    participant W as WAQI
    B->>S: GET /now and /forecast
    alt data older than 10 min
        S->>O: CAMS air quality, GFS weather
        S->>W: latest reading of each station
        S->>S: build the inputs, run the six model files
    end
    S-->>B: current values and 1-24 h forecast (JSON)
    B->>B: draw markers, color field and Next 24 hours strip
```

### How the app uses the model

The app trains nothing: it takes the six finished model files and only runs them.

1. **Import, once.** `airsense stack import --from ..` reads the files in `../Models_new/`, checks them and the notebook's table against the input contract (`airsense/stack/contract.py`), and compares their output with 20,000 predictions saved by the notebook. Only when every check passes does it copy the files to `models/stack/` and write their SHA-256 to `configs/stack.lock.json`.
2. **Load, at start.** `airsense serve` loads the files only if they match the lock, unpickling just the known classes (`airsense/stack/bundle.py`).
3. **Build the inputs, in Live.** `forecast.py` fills the inputs for each station and lead hour: the latest station reading held over the previous hours (or the CAMS field when there are no readings), and the GFS weather mapped onto ERA5 and then onto each station's instruments, with the dew point recomputed.
4. **Precompute History and Test.** `airsense stack archive` runs the models for every hour of 2013-2017 and `airsense export` writes the History files from it; `airsense backtest` runs them for March 2017 to February 2018 with the archive readings and ERA5 weather.

> [!NOTE]
> Step 1 needs `master_features_base.csv` and `test_predictions_stack.csv` from the notebook (`../Preprocessing_new/`), and `airsense stack archive` needs the table copy that step 1 writes. These files are not on GitHub because of their size; the repository already holds what the steps produce (model files, lock, History and Test files), so the app runs without them.

## Project structure

```text
ProjectApplication/
|-- airsense/                 Python package: the backend
|   |-- app/
|   |   |-- api.py            routes, CORS and rate limits
|   |   |-- live.py           Open-Meteo and WAQI fetches, 10 min cache
|   |   |-- measured.py       WAQI readings, US AQI back to ug/m3
|   |   |-- forecast.py       live forecasts from the model files
|   |   |-- bias.py           GFS weather mapped onto ERA5
|   |   |-- chat.py           chat assistant and its six data tools
|   |   |-- export.py         builds the History files
|   |   `-- backtest.py       builds the Test files
|   |-- data/                 download and cleaning of the station data
|   |-- stack/                import, checks and loading of the model files
|   `-- cli.py                the airsense command
|-- configs/                  chat prompt, AQI bands, stations, model checksums
|-- data/                     station list, weather curves, cleaned record
|-- models/stack/             the six model files
|-- scripts/                  dev_web.sh, boundary download, curve fitting
`-- web/                      the explorer (Vite, TypeScript, MapLibre)
    |-- src/
    |   |-- main.ts           entry point: globe, map and modes
    |   |-- layers.ts         color field, stations and wind
    |   |-- idw.ts            smoothing of station values into the field
    |   |-- live.ts           Live mode and its time bar
    |   |-- outlook.ts        Right now card and Next 24 hours strip
    |   |-- backtest.ts       Test mode
    |   `-- chat.ts           chat panel, streamed answers
    `-- public/data/          History and Test files, boundary, stations
```

## Requirements

| Requirement | Version | Used for |
| :-- | :-- | :-- |
| Python | 3.11, 3.12 or 3.13 | Backend |
| Node.js | 20.19+ or 22.12+ | Web explorer |
| [Anthropic API key](https://console.anthropic.com/) | Optional | Chat |
| [WAQI token](https://aqicn.org/data-platform/token/) | Optional, free | Live station readings |

## Setup

**1. Install** from the repository root:

```bash
cd ProjectApplication
python3.12 -m venv .venv    # or python3.11 / python3.13
source .venv/bin/activate
pip install -e ".[ml,app]"
cd web && npm install && cd ..
```

**2. Add your keys** (optional) in a `.env` file inside `ProjectApplication/`:

```dotenv
ANTHROPIC_API_KEY=
AIRSENSE_WAQI_TOKEN=
```

> [!IMPORTANT]
> `.env` holds your keys. It is git-ignored; never commit it.

## Run

Open two terminals in `ProjectApplication/`:

```bash
# Terminal 1: backend
.venv/bin/airsense serve --port 8000

# Terminal 2: web explorer
bash scripts/dev_web.sh
```

Then open **http://127.0.0.1:5173** in a desktop browser.

## Ethical considerations

### Fairness and bias

- **Uneven coverage.** 12 stations cover a city of about 16,400 km2, and 8 of its 16 districts have no station, so those districts are shown through stations farther away.
- **The color field is an estimate.** It smooths the station values (Gaussian kernel, sigma 18 km) and is never a measurement, not even at a station; the markers carry the real values.
- **Mixed sources in Live.** With a WAQI token the stations show their own readings. Without one the coarse CAMS field stands in, and in December 2026 checks it read 2 to 9 times the station values.
- **One AQI scale.** Categories follow China's HJ 633-2026, while aqicn.org shows the US EPA AQI, so the same air can get a different label.

### Privacy

- The app has no accounts, cookies or analytics; the explorer stores only the theme choice in the browser.
- The data are hourly readings from public monitoring stations; the app holds no personal data.
- Chat questions are sent to Anthropic's API to be answered, so do not type personal information. The backend logs a hash of each question, never its text.
- The browser loads basemaps from OpenFreeMap and OpenStreetMap and the font from Google Fonts, and these services see the visitor's IP address.

### Security

- API keys stay on the server in `.env`; the browser never receives them, and the WAQI token is kept out of the logs.
- The backend listens on 127.0.0.1 and accepts browser requests only from the explorer's address (CORS).
- Chat is limited to 10 questions per minute per client and 300 per day, which also caps the API cost.
- Inputs are validated; for example, forecast hours must be between 1 and 72.
- Model files are pickles, so the backend checks their SHA-256 against `configs/stack.lock.json` and allows only known classes when loading them.
- There is no login or HTTPS: the app is meant to run on your own machine, not on the public internet.

## Limitations and recommendations

### Known limitations

- Live depends on free third-party APIs. If a refresh fails, the backend keeps the last data and the explorer says how old they are.
- WAQI publishes readings about 2 h late and as US AQI. The backend converts them back to ug/m3 and drops readings older than 3 h, so a station that stops reporting shows no value and no forecast.
- Live forecasts are not validated against current measurements; in December 2026 checks they ran above the measured values.
- History and Test are fixed snapshots of 2013-2018 and do not update.
- The explorer is built for desktop browsers; there is no phone layout.
- Chat answers come from a language model and can be wrong.

### Recommendations for use

- Use the app to learn and explore, not for health or travel decisions; follow the official air-quality alerts of the Beijing authorities.
- For the value at a place, read the station markers, not the color field.
- Run the backend on your own machine, keep `.env` private, and set `AIRSENSE_CHAT_DAILY_CAP` to control the chat cost.
- Keep the data credits on the map when sharing screenshots.

## Additional information

### References

1. Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S. X. (2017). Cautionary tales on air-quality improvement in Beijing. *Proceedings of the Royal Society A*, 473(2205), 20170457. https://doi.org/10.1098/rspa.2017.0457
2. Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G
3. Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999-2049. https://doi.org/10.1002/qj.3803
4. Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649

### Licenses

The application uses these libraries and data, each under its own license.

| License | Libraries |
| :-- | :-- |
| BSD-3-Clause | pandas, NumPy, scikit-learn, joblib, Uvicorn, HTTPX, MapLibre GL JS |
| Apache-2.0 | PyArrow, Requests, XGBoost, CatBoost, Anthropic Python SDK, TypeScript |
| MIT | Pydantic, pydantic-settings, PyYAML, Rich, tabulate, FastAPI, SlowAPI, Vite |
| SIL OFL 1.1 | Inter typeface, loaded from Google Fonts |

| Data source | Used for | License |
| :-- | :-- | :-- |
| [UCI Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) | History | CC BY 4.0 |
| [quotsoft.net station archive](https://quotsoft.net/air/) | Test | None stated |
| [Open-Meteo](https://open-meteo.com/) (ERA5, CAMS, GFS) | Test, Live | CC BY 4.0; Copernicus license for ERA5 and CAMS |
| [World Air Quality Index Project](https://aqicn.org/) | Live station readings | [API terms](https://aqicn.org/api/tos/), with attribution |
| [OpenStreetMap](https://www.openstreetmap.org/copyright), [OpenFreeMap](https://openfreemap.org/) | City boundary, basemaps | ODbL 1.0 (OpenStreetMap contributors) |

The University of Alberta logo in `web/public/branding/` is a trademark of the University of Alberta.

### Contact

- Team: Marko Rasshchupkin, Tianxing Li and Esteban Ruiz Montiel (MEC E 594, University of Alberta).
- Questions and bug reports: [open an issue](https://github.com/Syzygetically/AirSense-Beijing/issues) in this repository.
