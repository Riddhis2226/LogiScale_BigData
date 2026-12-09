# LogiScale BigData — Supply Chain Analytics & Control Tower

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-AQE%20%2B%20Broadcast%20Joins-E25A1C?logo=apachespark&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Control%20Tower-FF4B4B?logo=streamlit&logoColor=white)
![Appwrite](https://img.shields.io/badge/Appwrite-Cloud-F02E65?logo=appwrite&logoColor=white)
![Gemini](https://img.shields.io/badge/AI%20Advisor-Gemini-4285F4?logo=googlegemini&logoColor=white)

**LogiScale BigData** is an end-to-end distributed big-data pipeline, predictive ML/DL forecasting suite, cloud artifact store, and executive **Supply Chain Control Tower** engineered to process **5,000,000 shipments** across **52 Indian warehouse hubs** and **240 shipping corridors**—delivering sub-second executive analytics backed by **Appwrite Cloud**.

## Contents

- [Highlights](#highlights)
- [System Architecture](#system-architecture)
- [Pipeline Stages](#pipeline-stages)
- [Tech Stack](#tech-stack)
- [Control Tower Capabilities](#control-tower-capabilities)
- [Verified Benchmarks](#verified-benchmarks)
- [10x and 100x Enterprise Cloud Scaling Blueprint](#10x-and-100x-enterprise-cloud-scaling-blueprint)
- [Repository Structure](#repository-structure)
- [Configuration](#configuration)
- [Local Setup](#local-setup)
- [Deploying on Streamlit Community Cloud](#deploying-on-streamlit-community-cloud)
- [Troubleshooting](#troubleshooting)

---

## Highlights

| Highlight | Result |
| :--- | :--- |
| **13.57x Spark query speedup** | Tuning PySpark Adaptive Query Execution (`AQE=True`) and Broadcast Joins cut heavy multi-table join runtime from **26.471s** down to **1.950s** while eliminating all `SortMergeJoin` shuffles. |
| **Zero data loss (100% row parity)** | Full Gold ETL completes in **35.35s** with automated verification confirming **5,000,000 / 5,000,000** shipments preserved end to end. |
| **$28.88M detention cost visibility** | Surfaces network-wide OTIF (**53.92%** vs. 85% SLA target), P90 tail delays (**45.05 min**), **75,416** GPS anomaly alerts, and **2 / 52** warehouses below reorder cover. |
| **39% lower demand forecast error** | LightGBM cuts 14-day demand WMAPE from **11.92%** (`SMA_7D` baseline) to **7.28%**, while PyTorch TFT achieves **79.95%** calibrated 80%-interval coverage. |
| **Ultra-lean cloud serving** | Pre-aggregated Gold artifacts total just **125 KB** in Appwrite Storage, keeping the live Streamlit dashboard fast and memory-light even inside 512 MB free cloud tiers. |

## System Architecture

```mermaid
flowchart LR
    A["01_generate_benchmark.py<br/>5M Shipments (70.3 MB Zstd)"] --> B["02_spark_etl.py<br/>PySpark AQE + Window Functions"]
    B --> C["03_train_ml_dl.py<br/>LightGBM + SHAP + IsoForest + TFT"]
    B --> D["Gold Parquet & JSON<br/>8 Artifacts (125 KB)"]
    C --> D
    D --> E["04_sync_appwrite.py<br/>Appwrite Storage + TablesDB Audit"]
    E --> F["app.py — Control Tower<br/>Streamlit + MapLibre GL + Plotly"]
    E --> G["AI Operations Advisor<br/>7 Read-Only Tools + Structured Briefs"]
    G --> F
```

## Pipeline Stages

1. **Synthetic Big-Data Generation & Engine Benchmark** (`scripts/01_generate_benchmark.py`): Generates 5,000,000 shipment logs (70.3 MB Zstd Parquet) and 18,980 warehouse-day inventory records (52 warehouses x 365 days), benchmarking Pandas, Polars, and PySpark load speed and driver RAM delta.
2. **Distributed PySpark ETL & DAG Optimization** (`scripts/02_spark_etl.py`): Computes 7-day and 30-day rolling delay/OTIF baselines, cumulative detention cost burn, and warehouse days-of-supply via PySpark Window Functions, alongside an A/B DAG execution plan benchmark (`AQE=False` vs. `AQE=True` + Broadcast Joins).
3. **Predictive ML, Anomaly Detection & DL Forecasting** (`scripts/03_train_ml_dl.py`): Trains LightGBM delay classifiers and regressors with SHAP attribution, Isolation Forest GPS anomaly scoring, and a 14-day demand forecast benchmark (`SMA_7D` vs. `LightGBM` vs. `PyTorch TFT`).
4. **Appwrite Cloud Sync** (`scripts/04_sync_appwrite.py`): Uploads all 8 Gold Parquet/JSON artifacts to Appwrite Storage (`logiscale_artifacts`) and records a verified run-audit row in Appwrite TablesDB (`logiscale_gold.pipeline_runs`).
5. **Interactive Control Tower** (`app.py`): Parallel-loaded Streamlit + Plotly web application (`src/appwrite_store.py`) paired with the resilient tool-calling **LogiScale AI Operations Advisor** (`src/gemini_copilot.py`).

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| Data generation & engine benchmark | Pandas, Polars, PySpark, Zstd Parquet |
| Distributed ETL | PySpark Window Functions, Adaptive Query Execution (AQE), Broadcast Joins |
| ML / DL | LightGBM, SHAP, Isolation Forest, PyTorch TFT (`neuralforecast`) |
| Cloud artifact store | Appwrite Storage + TablesDB |
| Dashboard | Streamlit, Plotly, MapLibre GL |
| AI Operations Advisor | Gemini (`google-genai`) with read-only tool calling and Pydantic-validated structured briefs |
| Tooling | Python 3.11, `uv`, Java 21 LTS, `pytest`, `ruff` |

## Control Tower Capabilities

| Tab | What Operations Teams Can Do |
| :--- | :--- |
| **Operations Overview** | Monitor network KPIs (OTIF, P90/P99 delay, detention exposure, stockout watch), inspect 7-day vs. 30-day delay trends, compare regional scorecards, and explore the interactive India MapLibre GL corridor map. |
| **Delivery Risk & Alerts** | Rank the highest-detention routes, inspect LightGBM SHAP delay drivers, analyze carrier and weather risk breakdowns, and review Isolation Forest GPS anomaly clusters. |
| **Demand & Reorder Planner** | Inspect per-warehouse 14-day demand forecasts (with 80% uncertainty bands), compare `SMA_7D` vs. `LightGBM` vs. `PyTorch TFT`, and export city-enriched reorder action lists as CSV. |
| **AI Operations Advisor** | Ask natural-language operational questions backed by 7 live read-only analytical tools, or generate a structured Executive Disruption Brief (with automatic retry and deterministic fallback during API spikes). |
| **Data Engine & Scale** | Review live Pandas vs. Polars vs. PySpark load benchmarks, the 13.57x Spark DAG optimization breakdown, and the interactive 1x-to-100x cloud cluster scaling estimator. |

Across all tabs:

- **Light / Dark theme switching**, global **Region** and **Reporting Window** filters, and one-click CSV/Markdown exports.
- **Cached data** reloads automatically every hour; use **Refresh Data** in the sidebar to reload immediately.
- **Local fallback**: if Appwrite credentials are unset or the cloud load fails, the app reads the Gold artifacts from local disk instead (see [Configuration](#configuration)).
- **Brief provenance**: when an Executive Brief is built from live telemetry rather than by the AI model, the dashboard says so.

## Verified Benchmarks

All figures below are measured on the 5,000,000-shipment dataset.

### 1. Data Engine Load Comparison

| Engine | Load & Aggregate Time (sec) | Peak Driver RAM Delta (MB) | Architectural Role |
| :--- | ---: | ---: | :--- |
| Pandas | 1.637 | 828.7 | Baseline single-threaded DataFrame |
| Polars | 0.051 | 162.9 | Ultra-fast local single-node analytics |
| PySpark | 8.053 | 0.0 | Distributed horizontal scale (off-driver JVM executors) |

### 2. Spark DAG Optimization

| Execution Plan | Shuffle Partitions | SortMergeJoins | BroadcastJoins | Runtime (sec) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`AQE=False`) | 200 | 2 | 0 | 26.471 | 1.00x |
| Tuned (`AQE=True` + Broadcast) | 16 | 0 | 4 | 1.950 | **13.57x** |

- **End-to-End Gold ETL**: `35.35s` total runtime, **5,000,000 / 5,000,000** row parity verified.

### 3. Network Baseline & Top High-Detention Corridors

| Network Metric | Value |
| :--- | ---: |
| Shipments | `5,000,000` |
| OTIF | `53.92%` |
| Average delay | `15.32 min` |
| P90 delay | `45.05 min` |
| Detention cost | `$28,883,672.09` |
| GPS anomaly alerts | `75,416` |
| Warehouses at stockout risk | `2 / 52` |

| Priority Corridor | Region | OTIF (%) | P90 Delay (min) | Detention Cost (USD) |
| :--- | :--- | ---: | ---: | ---: |
| `RT-0088` | West | 53.13% | 45.94 | $126,626.16 |
| `RT-0077` | North | 52.86% | 45.85 | $125,926.13 |
| `RT-0029` | Central | 53.47% | 45.24 | $124,313.26 |

### 4. Predictive ML & 14-Day Demand Forecasting

- **Delay Risk Classification & Regression (LightGBM)**: ROC-AUC `0.7447` | F1 `0.6822` | Delay MAE `13.36 min`
- **GPS Anomaly Detection (Isolation Forest)**: `824` anomalous route-days isolated across the network

| 14-Day Demand Model | WMAPE (%) | MAE (Units) | 80% Interval Coverage (%) |
| :--- | ---: | ---: | ---: |
| 7-Day Moving Average (`SMA_7D`) | 11.92% | 147.49 | 55.91% |
| **LightGBM Forecaster** | **7.28%** | **90.09** | 71.98% |
| PyTorch TFT (`neuralforecast`) | 12.43% | 153.84 | **79.95%** |

## 10x and 100x Enterprise Cloud Scaling Blueprint

| Scale Tier | Shipments | Raw Parquet Size | Recommended Cloud Spark Cluster | Storage, Partitioning & Serving Strategy |
| :--- | ---: | ---: | :--- | :--- |
| **Current (1x)** | 5M | ~70 MB | Local PySpark (8-core driver, 16 shuffle partitions) | Single-node Zstd Parquet + Appwrite Cloud Gold sync |
| **Growth (10x)** | 50M | ~700 MB | 2-4 worker nodes on Databricks / AWS EMR / Dataproc (4 vCPU, 16 GB RAM each) | Delta Lake / Iceberg on S3 or GCS, partitioned by `ship_month` and `region`, `AQE=True`, 64 MB broadcast threshold |
| **Enterprise (100x)** | 500M | ~7 GB | Autoscaling 8-16 Spot/Preemptible workers (8 vCPU, 32 GB RAM each) | Daily `ship_date` partitions + Z-Order on `(route_id, warehouse_id)`, incremental daily Gold merges, decoupled 125 KB-scale serving layer |

Because the Control Tower queries only pre-aggregated Gold tables from Appwrite Cloud rather than raw GPS logs, dashboard load time and RAM footprint stay flat even as upstream data grows 100x.

## Repository Structure

```text
LogiScale_BigData/
├── app.py                          # Streamlit Control Tower UI (5 tabs, Light/Dark themes)
├── requirements.txt                # Lean 9-package runtime dependencies for Streamlit Cloud
├── pyproject.toml                  # Full offline Spark/ML/DL & dev dependencies (uv)
├── .env.example                    # Environment variable template (no real secrets)
├── .gitignore                      # Excludes secrets, caches, virtualenvs, and local data/
├── scripts/
│   ├── 01_generate_benchmark.py    # 5M-row generator + Pandas/Polars/PySpark benchmark
│   ├── 02_spark_etl.py             # PySpark window functions + AQE/Broadcast DAG benchmark
│   ├── 03_train_ml_dl.py           # LightGBM + SHAP + Isolation Forest + PyTorch TFT
│   └── 04_sync_appwrite.py         # Uploads 8 Gold artifacts & audit row to Appwrite Cloud
├── src/
│   ├── appwrite_store.py           # Parallel Appwrite Cloud reader, schema validation & KPIs
│   └── gemini_copilot.py           # 7-tool AI Operations Advisor, retries & fallback brief
└── tests/
    └── test_pipeline.py            # Automated row-parity, KPI & schema unit tests
```

## Configuration

Copy `.env.example` to `.env` and fill in your values. On Streamlit Community Cloud, set the same keys as top-level secrets (see [Deploying](#deploying-on-streamlit-community-cloud)); top-level secrets are exposed to the app as environment variables.

| Variable | Required | Default | Purpose |
| :--- | :---: | :--- | :--- |
| `APPWRITE_ENDPOINT` | For cloud | — | Appwrite Cloud API endpoint, e.g. `https://sgp.cloud.appwrite.io/v1` |
| `APPWRITE_PROJECT_ID` | For cloud | — | Appwrite project ID |
| `APPWRITE_API_KEY` | For cloud | — | Server API key with Storage and TablesDB access |
| `APPWRITE_DATABASE_ID` | No | `logiscale_gold` | TablesDB database holding the `pipeline_runs` audit table |
| `APPWRITE_BUCKET_ID` | No | `logiscale_artifacts` | Storage bucket holding the 8 Gold artifacts |
| `GEMINI_API_KEY` | For AI | — | Enables the AI Operations Advisor and AI-written briefs |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Gemini model used by the advisor |
| `GEMINI_TIMEOUT_SEC` | No | `45` | Per-request timeout for Gemini calls |
| `GEMINI_THINKING_LEVEL` | No | `low` | Thinking level for the tool-calling advisor on Gemini 3.x models (`minimal`, `low`, `medium`, `high`); leave empty to disable |
| `DATA_DIR` | No | `data` | Local fallback folder containing `gold/mart_*.parquet` and `artifacts/*.json` |

**What happens when something is missing**

- **No Appwrite credentials, or the cloud load fails:** the app falls back to the local Gold files in `DATA_DIR`. If those are missing or have a mismatched schema, the dashboard shows a single error naming the problem.
- **No `GEMINI_API_KEY`:** the Advisor chat explains that it is not configured, and Executive Briefs are built directly from live telemetry.
- **Gemini rate limits or outages (429 / 5xx / network errors):** requests retry with backoff, then fall back to a deterministic telemetry summary. Authentication and model-name errors (400 / 401 / 403 / 404) are reported as errors instead of being masked.

## Local Setup

### Prerequisites

| Requirement | Notes |
| :--- | :--- |
| **Python 3.11** and **`uv`** | Environment and dependency management |
| **Java 21 LTS** (`JAVA_HOME`) | Needed for local PySpark execution |
| **Hadoop Windows binaries** | `winutils.exe` and `hadoop.dll` in `C:\hadoop\bin` (Windows only) |

### Install & Run (Windows `cmd` + `uv`)

```bat
uv sync --group dev
copy .env.example .env
```

Add your Appwrite Cloud and AI advisor credentials to `.env`, then run the end-to-end pipeline, automated checks, and dashboard:

```bat
uv run python scripts\01_generate_benchmark.py --scale standard
uv run python scripts\02_spark_etl.py
uv run python scripts\03_train_ml_dl.py
uv run python scripts\04_sync_appwrite.py
uv run pytest
uv run ruff check .
uv run streamlit run app.py
```

### Quality Gates

- **Automated Verification**: `pytest` validates Gold artifact schemas, KPI integrity, and 100% row parity (`6 passed`); `ruff check .` enforces strict lint and style rules (`E, F, I, UP, B, SIM, PERF, RUF`) with zero warnings.

## Deploying on Streamlit Community Cloud

1. Push this repository to GitHub (confirm `.env` and `data/` are ignored via `git status`).
2. In **Streamlit Community Cloud**, click **New app**, select this repository, set **Main file path** to `app.py`, and select **Python 3.11** under **Advanced settings**.
3. Streamlit Community Cloud automatically installs from the lean **`requirements.txt`** (excluding PySpark, PyTorch, and LightGBM for fast ~45-second builds).
4. Paste your credentials into **Advanced settings -> Secrets** as top-level TOML keys:

```toml
APPWRITE_ENDPOINT = "https://sgp.cloud.appwrite.io/v1"
APPWRITE_PROJECT_ID = "your_project_id"
APPWRITE_API_KEY = "your_server_api_key"
APPWRITE_DATABASE_ID = "logiscale_gold"
APPWRITE_BUCKET_ID = "logiscale_artifacts"
GEMINI_API_KEY = "your_api_key"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

5. Click **Deploy**.

## Troubleshooting

| Symptom | Likely cause and fix |
| :--- | :--- |
| Dashboard shows "could not load its data" | Neither Appwrite nor local data could be read. Check the `APPWRITE_*` values in `.env`, or point `DATA_DIR` at a folder containing `gold/` and `artifacts/`. A schema error lists the missing columns. |
| Advisor says it is not configured | `GEMINI_API_KEY` is missing or still a placeholder. Add a valid key and restart. |
| Advisor reports an HTTP 404 or "model not found" | Check `GEMINI_MODEL` spelling. |
| Advisor reports an HTTP 401 or 403 | The Gemini API key was rejected or lacks permission. Check `GEMINI_API_KEY`. |
| Brief or chat answer is labeled as built from live telemetry | The AI engine was unavailable or not configured. The figures are still computed from the live Gold data. |
| Numbers look out of date after a pipeline re-run | Click **Refresh Data** in the sidebar (cloud data is otherwise cached for one hour). |
