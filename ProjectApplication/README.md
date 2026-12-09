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
  <a href="#setup">Setup</a> | <a href="#run">Run</a> | <a href="#licenses">Licenses</a> | <a href="#references">References</a>
</p>

---

This folder holds the web application: a Python backend that runs the six stacked models, and a web explorer that shows the stations on a 3D globe and a 2D map. The model itself is described in the [repository root](../README.md).

| Mode | What it shows | Backend |
| :-- | :-- | :-: |
| **History** | The 2013-2017 record with the model's 3 h and 24 h forecasts | Not needed |
| **Test** | Forecasts for March 2017 to February 2018, a year the model never saw, against measured values | Not needed |
| **Live** | Current values and a 1-24 h forecast of six pollutants | Needed |
| **Chat** | Answers about the stations and the forecasts | Needed |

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

## Licenses

The application uses these libraries and data, each under its own license.

### Libraries

| License | Libraries |
| :-- | :-- |
| BSD-3-Clause | pandas, NumPy, scikit-learn, joblib, Uvicorn, HTTPX, MapLibre GL JS |
| Apache-2.0 | PyArrow, Requests, XGBoost, CatBoost, Anthropic Python SDK, TypeScript |
| MIT | Pydantic, pydantic-settings, PyYAML, Rich, tabulate, FastAPI, SlowAPI, Vite |
| SIL OFL 1.1 | Inter typeface, loaded from Google Fonts |

### Data

| Source | Used for | License |
| :-- | :-- | :-- |
| [UCI Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) | History, model training | CC BY 4.0 |
| [quotsoft.net station archive](https://quotsoft.net/air/) | Test | None stated |
| [Open-Meteo](https://open-meteo.com/) (ERA5, CAMS, GFS) | Weather, Live | CC BY 4.0; Copernicus license for ERA5 and CAMS |
| [World Air Quality Index Project](https://aqicn.org/) | Live station readings | [API terms](https://aqicn.org/api/tos/), with attribution |
| [OpenStreetMap](https://www.openstreetmap.org/copyright), [OpenFreeMap](https://openfreemap.org/) | City boundary, basemaps | ODbL 1.0 (OpenStreetMap contributors) |

The University of Alberta logo in `web/public/branding/` is a trademark of the University of Alberta.

## References

1. Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S. X. (2017). Cautionary tales on air-quality improvement in Beijing. *Proceedings of the Royal Society A*, 473(2205), 20170457. https://doi.org/10.1098/rspa.2017.0457
2. Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G
3. Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999-2049. https://doi.org/10.1002/qj.3803
4. Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649
