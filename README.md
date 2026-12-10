<div align="center">

<img src="assets/banner.png" alt="LogiScale BigData — Supply Chain Analytics & Control Tower" width="100%" />

# LogiScale BigData
### Supply Chain Analytics · Predictive Intelligence · Operations Control Tower

**5 million shipments. 52 warehouse hubs. 240 shipping corridors. One interactive control tower.**

[**Open Live Control Tower ↗**](https://logiscale-bigdata.streamlit.app)

</div>

---

## The signal at a glance

| **5M** | **52** | **240** | **13.57×** | **39%** |
|:---:|:---:|:---:|:---:|:---:|
| Shipments analyzed | Warehouse hubs | Shipping corridors | Faster tuned Spark DAG | Lower 14-day WMAPE |

<sub>Project benchmark results from the supplied 5-million-shipment dataset; see the benchmark tables below for configurations and measurements.</sub>

## What the data says

| Area | Measured result |
|---|---:|
| On-time, in-full (OTIF) | **53.92%** |
| P90 delivery delay | **45.05 min** |
| Detention exposure | **$28.88M** |
| GPS alerts | **75,416** |
| Hubs reporting stockouts | **2 of 52** |
| LightGBM 14-day demand WMAPE | **7.28%** |
| PyTorch TFT 80% interval coverage | **79.95%** |

## From shipment data to operational decisions

```mermaid
flowchart LR
    A[("Shipment & inventory<br/>benchmark data")] --> B["PySpark ETL<br/>AQE · joins · windows"]
    B --> C["Gold datasets<br/>Parquet + JSON"]
    B --> D["Model training<br/>LightGBM · SHAP<br/>Isolation Forest · TFT"]
    D --> C
    C --> E[("Appwrite Cloud<br/>Storage + TablesDB")]
    E --> F["Streamlit Control Tower<br/>Plotly · MapLibre GL"]
    E --> G["AI Operations Advisor<br/>7 read-only tools"]
    G --> F

    classDef data fill:#102A43,stroke:#38BDF8,color:#F8FAFC
    classDef compute fill:#172554,stroke:#818CF8,color:#F8FAFC
    classDef serve fill:#12372A,stroke:#34D399,color:#F8FAFC
    class A,C,E data
    class B,D compute
    class F,G serve
```

### Pipeline stages

| Stage | What happens |
|---|---|
| **01 · Generate** | Create 5M shipment records and 18,980 inventory rows; benchmark Pandas, Polars, and PySpark. |
| **02 · Process** | Run PySpark ETL with rolling 7-/30-day metrics, window functions, AQE, and broadcast joins. |
| **03 · Model** | Train LightGBM delay models with SHAP, Isolation Forest GPS anomaly detection, and 14-day demand models (SMA, LightGBM, TFT). |
| **04 · Publish** | Sync 8 Gold Parquet/JSON artifacts to Appwrite Storage and log pipeline runs in TablesDB. |
| **05 · Explore** | Serve the Streamlit Control Tower and AI Operations Advisor from cloud data. |

## The Control Tower

[**Launch the live app ↗**](https://logiscale-bigdata.streamlit.app)

<p align="center">
  <img src="assets/dashboard_preview%20(1).png" alt="Dashboard preview 1" width="32%" />
  <img src="assets/dashboard_preview%20(2).png" alt="Dashboard preview 2" width="32%" />
  <img src="assets/dashboard_preview%20(3).png" alt="Dashboard preview 3" width="32%" />
</p>

| Module | What it delivers |
|---|---|
| **Operations Overview** | OTIF, delay, detention, stockout KPIs, trends, regional scorecard, and India corridor map |
| **Delivery Risk & Alerts** | Detention routes, SHAP delay drivers, carrier/weather splits, and GPS anomaly clusters |
| **Demand & Reorder Planner** | 14-day warehouse forecasts, 80% intervals, model comparison, and CSV export |
| **AI Operations Advisor** | Natural-language questions through 7 read-only tools and structured disruption briefs |
| **Data Engine & Scale** | Pandas/Polars/PySpark benchmarks, Spark DAG comparison, and 1×–100× scaling estimator |

Global controls include region/window filters, light/dark themes, CSV/Markdown exports, a one-hour cache with manual refresh, and local-data fallback when Appwrite is not configured.

### Resilient data access

```mermaid
flowchart TD
    A["Streamlit Control Tower"] --> B{"Appwrite configured?"}
    B -->|Yes| C[("Appwrite Gold artifacts")]
    B -->|No| D[("Local DATA_DIR<br/>Gold + artifacts")]
    C --> E["Validate & load data"]
    D --> E
    E --> F["KPIs, maps, forecasts<br/>and dashboard views"]
    G["Gemini API available?"] --> H["AI-generated brief"]
    G -->|No / transient failure| I["Deterministic telemetry brief"]
```

The application also documents retries for transient Gemini API failures and a deterministic brief fallback; authentication and model errors are surfaced.

## Benchmarks that matter

### Spark execution

| Run | Configuration | Time | Plan / resource detail |
|---|---|---:|---|
| Baseline DAG | AQE off, 200 partitions | 26.471 s | 2 SortMergeJoins; 0 BroadcastJoins |
| Tuned DAG | AQE on, 16 partitions | **1.950 s** | 0 SortMergeJoins; 4 BroadcastJoins |
| **Measured speedup** | | **13.57×** | |

### Data-engine load and aggregate

| Engine | Time | Driver RAM delta |
|---|---:|---:|
| Pandas | 1.637 s | 828.7 MB |
| Polars | **0.051 s** | 162.9 MB |
| PySpark | 8.053 s | 0.0 MB (JVM executors) |

### Forecast comparison

| Model | WMAPE | MAE (units) | 80% interval coverage |
|---|---:|---:|---:|
| SMA_7D | 11.92% | 147.49 | 55.91% |
| **LightGBM** | **7.28%** | **90.09** | 71.98% |
| PyTorch TFT | 12.43% | 153.84 | **79.95%** |

Additional measured results: LightGBM delay ROC-AUC **0.7447**, F1 **0.6822**, delay MAE **13.36 min**; Isolation Forest identified **824 anomalous route-days**.

## Designed for scale

| Scenario | Shipments | Approx. raw Parquet | Proposed compute / serving approach |
|---|---:|---:|---|
| **Current · 1×** | 5M | ~70 MB | Local PySpark; 8-core, 16 partitions; 125 KB Gold artifacts |
| **Growth · 10×** | 50M | ~700 MB | 2–4 cloud nodes; Delta/Iceberg; partition by month and region |
| **Enterprise · 100×** | 500M | ~7 GB | 8–16 Spot nodes; date partitioning; incremental Gold merges |

The 10× and 100× rows are **scaling designs/estimates**, not benchmarked production deployments. The current dashboard reads pre-aggregated Gold artifacts (reported total: **125 KB**).

## Technology

| Layer | Stack |
|---|---|
| Data engineering | Python 3.11, PySpark, Polars, Pandas, Zstandard Parquet |
| ML / deep learning | LightGBM, SHAP, Isolation Forest, PyTorch TFT (`neuralforecast`) |
| Cloud & application | Appwrite Cloud (Storage + TablesDB), Streamlit, Plotly, MapLibre GL |
| AI assistant | Gemini (`google-genai`), Pydantic structured briefs |
| Tooling | `uv`, Java 21 LTS, `pytest`, `ruff` |

## Run locally

**Prerequisites:** Python 3.11, `uv`, Java 21 LTS (`JAVA_HOME`). On Windows, the project also documents Hadoop binaries (`winutils.exe`, `hadoop.dll`) under `C:\hadoop\bin`.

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

For a quick dashboard launch using available local Gold data, run the final command after configuring the environment/data as needed.

## Configuration

Copy `.env.example` to `.env` locally, or add the required values as Streamlit Community Cloud secrets.

| Variable | Purpose |
|---|---|
| `APPWRITE_ENDPOINT` | Appwrite API endpoint |
| `APPWRITE_PROJECT_ID` | Appwrite project |
| `APPWRITE_API_KEY` | Server API key for Storage and TablesDB |
| `APPWRITE_DATABASE_ID` | TablesDB database (default: `logiscale_gold`) |
| `APPWRITE_BUCKET_ID` | Storage bucket (default: `logiscale_artifacts`) |
| `GEMINI_API_KEY` | Enables the AI Operations Advisor |
| `GEMINI_MODEL` | Advisor model (default in project: `gemini-3.5-flash-lite`) |
| `GEMINI_TIMEOUT_SEC` | Request timeout (default: `45`) |
| `GEMINI_THINKING_LEVEL` | Advisor thinking budget |
| `DATA_DIR` | Local fallback directory (default: `data`) |

**Fallback behavior:** Without Appwrite configuration, the app uses `DATA_DIR`. Without a Gemini key—or after transient `429`/`5xx` failures—the advisor can fall back to a deterministic telemetry brief. Authentication and model `400`/`401`/`403`/`404` errors are surfaced explicitly.

## Repository map

```text
LogiScale_BigData/
├── app.py
├── assets/
│   ├── banner.png
│   ├── dashboard_preview (1).png
│   ├── dashboard_preview (2).png
│   └── dashboard_preview (3).png
├── pipeline/
│   ├── 01_generate_benchmark.py
│   ├── 02_spark_etl.py
│   ├── 03_train_ml_dl.py
│   └── 04_sync_appwrite.py
├── src/
│   ├── appwrite_store.py
│   └── gemini_copilot.py
├── tests/
│   └── test_pipeline.py
├── .env.example
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Notes & interpretation

- The 5M shipment dataset is generated for this project; do not present it as real carrier/customer telemetry.
- The 13.57× result is the measured Spark DAG comparison shown above, not a universal speedup claim.
- The 10×/100× infrastructure rows are proposed scale-out configurations.
- Forecast metrics describe the supplied evaluation; they do not guarantee future forecast performance.

---

<div align="center">

**Built by Riddhima Singh**

[GitHub](https://github.com/Riddhis2226)

[**Open LogiScale Control Tower ↗**](https://logiscale-bigdata.streamlit.app)

</div>
