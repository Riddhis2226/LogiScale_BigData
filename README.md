# LogiScale BigData — Supply Chain Analytics & Control Tower

[](https://logiscale-bigdata.streamlit.app)





**LogiScale BigData** processes **5,000,000 shipments** across **52 Indian warehouse hubs** and **240 shipping corridors** using PySpark, LightGBM, and PyTorch TFT, serving sub-second analytics from **Appwrite Cloud** to an interactive **Streamlit Control Tower**.

**Live Control Tower:** https://logiscale-bigdata.streamlit.app

## Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Control Tower Capabilities](#control-tower-capabilities)
- [Verified Benchmarks](#verified-benchmarks)
- [10x & 100x Cloud Scaling](#10x--100x-cloud-scaling)
- [Repository Structure](#repository-structure)
- [Configuration](#configuration)
- [Local Setup](#local-setup)
- [Streamlit Cloud Deployment](#streamlit-cloud-deployment)
- [Troubleshooting](#troubleshooting)

---

## Highlights

| Metric | Verified Result |
| :--- | :--- |
| **Spark Query Speedup** | **13.57x** faster (`26.471s` -> `1.950s`) via `AQE=True` + Broadcast Joins (`0` `SortMergeJoin` shuffles) |
| **Zero Data Loss** | **100% row parity** (`5,000,000 / 5,000,000` shipments) across a `35.35s` end-to-end Gold ETL |
| **Network Visibility** | **53.92%** OTIF, **45.05 min** P90 delay, **$28.88M** detention exposure, **75,416** GPS alerts, **2 / 52** stockout hubs |
| **Forecast Accuracy** | LightGBM cuts 14-day WMAPE by **39%** (`11.92%` -> `7.28%`); PyTorch TFT hits **79.95%** 80%-interval coverage |
| **Cloud Footprint** | **125 KB** total Gold artifacts in Appwrite Storage, keeping live dashboard RAM well within 512 MB tiers |

## Architecture

```mermaid
flowchart LR
    A["01_generate_benchmark.py<br/>5M Shipments (70.3 MB Zstd)"] --> B["02_spark_etl.py<br/>PySpark AQE + Window Functions"]
    B --> C["03_train_ml_dl.py<br/>LightGBM + SHAP + IsoForest + TFT"]
    B --> D["Gold Parquet & JSON<br/>8 Artifacts (125 KB)"]
    C --> D
    D --> E["04_sync_appwrite.py<br/>Appwrite Storage + TablesDB"]
    E --> F["app.py — Control Tower<br/>Streamlit + MapLibre GL + Plotly"]
    E --> G["AI Operations Advisor<br/>7 Read-Only Tools + Briefs"]
    G --> F
```

1. **Data Generation & Benchmark** (`pipeline/01_generate_benchmark.py`): Synthesizes 5M shipments (70.3 MB Zstd Parquet) and 18,980 inventory rows (52 hubs x 365 days); benchmarks Pandas, Polars, and PySpark.
2. **Distributed Spark ETL** (`pipeline/02_spark_etl.py`): Runs rolling Window Functions (7-day/30-day delay & OTIF, cumulative detention, days of supply) and compares Baseline vs. AQE + Broadcast DAG plans.
3. **ML, Anomaly & DL Suite** (`pipeline/03_train_ml_dl.py`): Trains LightGBM delay models + SHAP, Isolation Forest GPS anomaly detection, and 14-day demand models (`SMA_7D` vs. `LightGBM` vs. `PyTorch TFT`).
4. **Cloud Sync** (`pipeline/04_sync_appwrite.py`): Uploads 8 Gold Parquet/JSON artifacts to Appwrite Storage (`logiscale_artifacts`) and logs an audit row in TablesDB (`logiscale_gold.pipeline_runs`).
5. **Control Tower** (`app.py`): Parallel Appwrite reader (`src/appwrite_store.py`) + resilient 7-tool **AI Operations Advisor** (`src/gemini_copilot.py`).

## Tech Stack

| Layer | Stack |
| :--- | :--- |
| **Data & ETL** | Python 3.11, PySpark (AQE, Broadcast Joins, Window Functions), Polars, Pandas, Zstd Parquet |
| **ML & DL** | LightGBM, SHAP, Isolation Forest, PyTorch TFT (`neuralforecast`) |
| **Cloud & UI** | Appwrite Cloud (Storage + TablesDB), Streamlit, Plotly, MapLibre GL |
| **AI Advisor** | Gemini (`google-genai`), 7 read-only tools, Pydantic structured briefs |
| **Tooling** | `uv`, Java 21 LTS, `pytest`, `ruff` |

## Control Tower Capabilities

| Tab | Core Capabilities |
| :--- | :--- |
| **Operations Overview** | Network KPIs (OTIF, P90/P99 delay, detention, stockouts), 7D vs. 30D trend, regional scorecard, India MapLibre GL corridor map |
| **Delivery Risk & Alerts** | Top detention routes, LightGBM SHAP delay drivers, carrier/weather risk splits, Isolation Forest GPS anomaly clusters |
| **Demand & Reorder Planner** | Per-warehouse 14-day forecasts with 80% bands, `SMA_7D` vs. `LightGBM` vs. `PyTorch TFT` comparison, CSV reorder export |
| **AI Operations Advisor** | Natural-language Q&A via 7 live tools and structured Executive Disruption Briefs (retry + deterministic fallback on API spikes) |
| **Data Engine & Scale** | Live Pandas/Polars/PySpark benchmarks, 13.57x Spark DAG comparison, interactive 1x-to-100x cloud scaling estimator |

- **Global Controls**: Light/Dark themes, Region & Window filters, CSV/Markdown exports, 1-hour cache with **Refresh Data**, and automatic local fallback when Appwrite is unset.

## Verified Benchmarks

Measured on the 5,000,000-shipment dataset:

### Engine Load & Spark DAG

| Benchmark | Configuration | Time (sec) | Driver RAM Δ / Plan Detail |
| :--- | :--- | ---: | :--- |
| **Load & Aggregate** | Pandas | 1.637 | `828.7 MB` driver RAM |
| **Load & Aggregate** | Polars | 0.051 | `162.9 MB` driver RAM |
| **Load & Aggregate** | PySpark | 8.053 | `0.0 MB` driver RAM (JVM executors) |
| **Spark DAG (Baseline)** | `AQE=False`, `200` parts | 26.471 | `2` SortMergeJoins, `0` BroadcastJoins (`1.00x`) |
| **Spark DAG (Tuned)** | `AQE=True`, `16` parts | **1.950** | `0` SortMergeJoins, `4` BroadcastJoins (**`13.57x`**) |

### Network KPIs & Top Corridors

- **Network**: `5,000,000` shipments | `53.92%` OTIF | `15.32 min` avg delay | `45.05 min` P90 delay | `$28,883,672.09` detention | `75,416` GPS alerts | `2 / 52` stockout hubs.
- **Top Detention Routes**: `RT-0088` (West, `53.13%` OTIF, `$126,626.16`), `RT-0077` (North, `52.86%` OTIF, `$125,926.13`), `RT-0029` (Central, `53.47%` OTIF, `$124,313.26`).

### ML & 14-Day Demand Forecasting

- **Delay & Anomalies**: LightGBM ROC-AUC `0.7447` | F1 `0.6822` | Delay MAE `13.36 min` | Isolation Forest `824` anomalous route-days.

| Model | WMAPE (%) | MAE (Units) | 80% Interval Coverage (%) |
| :--- | ---: | ---: | ---: |
| `SMA_7D` | 11.92% | 147.49 | 55.91% |
| **LightGBM** | **7.28%** | **90.09** | 71.98% |
| **PyTorch TFT** | 12.43% | 153.84 | **79.95%** |

## 10x & 100x Cloud Scaling

| Tier | Shipments | Raw Parquet | Cloud Spark Cluster | Partitioning & Serving Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **1x (Current)** | 5M | ~70 MB | Local PySpark (8-core, 16 parts) | Zstd Parquet + 125 KB Appwrite Gold sync |
| **10x (Growth)** | 50M | ~700 MB | 2-4 nodes (EMR/Databricks/Dataproc, 4 vCPU / 16 GB) | Delta/Iceberg on S3/GCS, partitioned by `(ship_month, region)`, 64 MB broadcast |
| **100x (Enterprise)** | 500M | ~7 GB | 8-16 Spot nodes (8 vCPU / 32 GB) | `ship_date` partitions + Z-Order `(route_id, warehouse_id)`, incremental Gold merges |

Because the Control Tower only reads pre-aggregated Gold tables (~125 KB), dashboard latency stays sub-second as raw volume grows 100x.

## Repository Structure

```text
LogiScale_BigData/
├── app.py                  # Streamlit Control Tower UI (5 tabs, Light/Dark)
├── requirements.txt        # Lean 9-package runtime deps for Streamlit Cloud
├── pyproject.toml          # Full offline Spark/ML/DL & dev deps (uv)
├── .env.example            # Environment variable template (no secrets)
├── .gitignore              # Excludes .env, caches, virtualenvs, and data/
├── pipeline/
│   ├── 01_generate_benchmark.py
│   ├── 02_spark_etl.py
│   ├── 03_train_ml_dl.py
│   └── 04_sync_appwrite.py
├── src/
│   ├── appwrite_store.py   # Parallel Appwrite reader, validation & KPIs
│   └── gemini_copilot.py   # 7-tool AI Advisor, retries & fallback brief
└── tests/
    └── test_pipeline.py    # Automated row-parity & schema tests (6/6)
```

## Configuration

Copy `.env.example` to `.env` locally, or add the same keys as top-level TOML secrets on Streamlit Community Cloud:

| Variable | Required | Default | Purpose |
| :--- | :---: | :--- | :--- |
| `APPWRITE_ENDPOINT` | Cloud | — | Appwrite endpoint (e.g. `https://sgp.cloud.appwrite.io/v1`) |
| `APPWRITE_PROJECT_ID` | Cloud | — | Appwrite project ID |
| `APPWRITE_API_KEY` | Cloud | — | Server API key (Storage + TablesDB read/write) |
| `APPWRITE_DATABASE_ID` | No | `logiscale_gold` | TablesDB database for `pipeline_runs` |
| `APPWRITE_BUCKET_ID` | No | `logiscale_artifacts` | Storage bucket for the 8 Gold artifacts |
| `GEMINI_API_KEY` | AI | — | Enables AI Operations Advisor & AI-written briefs |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Model ID for the advisor |
| `GEMINI_TIMEOUT_SEC` | No | `45` | Per-request timeout (seconds) |
| `GEMINI_THINKING_LEVEL` | No | `low` | Thinking budget (`minimal`, `low`, `medium`, `high`, or empty) |
| `DATA_DIR` | No | `data` | Local fallback folder (`gold/` + `artifacts/`) |

**Graceful Fallbacks**: Missing Appwrite config falls back to `DATA_DIR`; missing `GEMINI_API_KEY` or transient `429/5xx` errors trigger backoff retries and then a deterministic live-telemetry brief (auth/model `400/401/403/404` errors surface explicitly).

## Local Setup

**Prerequisites:** Python `3.11`, `uv`, Java `21 LTS` (`JAVA_HOME`), and Windows Hadoop binaries (`winutils.exe`, `hadoop.dll` in `C:\hadoop\bin`).

```bat
uv sync --group dev
copy .env.example .env
uv run python pipeline\01_generate_benchmark.py --scale standard
uv run python pipeline\02_spark_etl.py
uv run python pipeline\03_train_ml_dl.py
uv run python pipeline\04_sync_appwrite.py
uv run pytest
uv run ruff check .
uv run streamlit run app.py
```

## Streamlit Cloud Deployment

1. Push to GitHub (verify `.env` and `data/` are excluded).
2. In **Streamlit Community Cloud**, create a new app pointing to `app.py` with **Python 3.11** (uses `requirements.txt`).
3. Add top-level TOML keys under **Settings -> Secrets**:

```toml
APPWRITE_ENDPOINT = "https://sgp.cloud.appwrite.io/v1"
APPWRITE_PROJECT_ID = "your_project_id"
APPWRITE_API_KEY = "your_server_api_key"
APPWRITE_DATABASE_ID = "logiscale_gold"
APPWRITE_BUCKET_ID = "logiscale_artifacts"
GEMINI_API_KEY = "your_api_key"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| **"Could not load its data"** | Verify `APPWRITE_*` credentials or ensure `DATA_DIR` contains valid `gold/` and `artifacts/` files. |
| **Advisor not configured / `401` / `403`** | Set a valid `GEMINI_API_KEY` and restart. |
| **Advisor `404` / model not found** | Check `GEMINI_MODEL` spelling. |
| **Brief labeled "built from live telemetry"** | AI endpoint was unavailable; numbers are still live from Gold data. |
| **Stale metrics after re-running pipeline** | Click **Refresh Data** in the sidebar (cloud cache TTL is 1 hour). |