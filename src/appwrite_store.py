"""Read-only Gold Data Store backed by Appwrite Cloud (Storage + TablesDB).

Downloads the 5 Gold Parquet marts and 3 JSON metric artifacts from Appwrite
Storage in parallel, falling back to the local ``data/`` directory if Appwrite
credentials are unset or the cloud load fails. Exposes grounded, validated
analytical query helpers for the Streamlit dashboard and the AI Advisor.
"""

from __future__ import annotations

import io
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from appwrite.client import Client
from appwrite.exception import AppwriteException
from appwrite.query import Query
from appwrite.services.storage import Storage
from appwrite.services.tables_db import TablesDB
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Columns the dashboard and advisor depend on. Checked once at load time so a
# schema drift produces one clear error (or a cloud -> local fallback) instead
# of a KeyError deep inside a chart callback.
REQUIRED_COLUMNS: dict[str, frozenset[str]] = {
    "route_kpis": frozenset(
        {
            "route_id",
            "region",
            "origin_warehouse_id",
            "dest_warehouse_id",
            "distance_km",
            "shipments_cnt",
            "otif_pct",
            "avg_delay_min",
            "p90_delay_min",
            "p99_delay_min",
            "detention_cost_usd",
            "gps_anomaly_cnt",
        }
    ),
    "daily_kpis": frozenset(
        {
            "event_date",
            "region",
            "rolling_7d_delay",
            "rolling_30d_delay",
            "otif_pct",
            "cum_detention_usd",
        }
    ),
    "warehouse_inventory": frozenset(
        {
            "warehouse_id",
            "region",
            "capacity_tier",
            "days_of_cover",
            "on_hand_units",
            "reorder_point",
            "avg_demand_30d",
            "std_demand_30d",
            "avg_lead_time_days",
            "stockout_risk",
            "safety_stock",
        }
    ),
    "demand_forecasts": frozenset(
        {
            "warehouse_id",
            "forecast_date",
            "model_name",
            "p10_pred",
            "p50_pred",
            "p90_pred",
            "actual_units",
        }
    ),
    "delay_risk_shap": frozenset(
        {
            "shipment_id",
            "route_id",
            "region",
            "carrier",
            "weather",
            "risk_tier",
            "top_shap_driver",
            "late_prob",
            "anomaly_score",
            "detention_cost_usd",
            "pred_delay_min",
            "delay_min",
        }
    ),
}

# route sort keys -> ascending? (a *worse* route has a higher delay/cost but a lower OTIF)
ROUTE_SORT_KEYS: dict[str, bool] = {
    "avg_delay_min": False,
    "p90_delay_min": False,
    "detention_cost_usd": False,
    "otif_pct": True,
}


@dataclass(frozen=True)
class GoldBundle:
    """In-memory bundle of all Gold marts, benchmark/model metrics, and audit metadata."""

    source: str
    route_kpis: pd.DataFrame
    daily_kpis: pd.DataFrame
    warehouse_inventory: pd.DataFrame
    demand_forecasts: pd.DataFrame
    delay_risk_shap: pd.DataFrame
    engine_benchmark: dict[str, Any]
    spark_dag_metrics: dict[str, Any]
    model_metrics: dict[str, Any]
    latest_audit: dict[str, Any]


def _build_appwrite_client() -> tuple[Client, str, str] | None:
    """Return configured Appwrite client or None if credentials are not configured."""
    load_dotenv()
    endpoint = os.getenv("APPWRITE_ENDPOINT", "").strip()
    project_id = os.getenv("APPWRITE_PROJECT_ID", "").strip()
    api_key = os.getenv("APPWRITE_API_KEY", "").strip()
    database_id = os.getenv("APPWRITE_DATABASE_ID", "logiscale_gold").strip()
    bucket_id = os.getenv("APPWRITE_BUCKET_ID", "logiscale_artifacts").strip()

    if not endpoint or not project_id or not api_key or api_key.startswith("your_"):
        return None

    client = Client()
    client.set_endpoint(endpoint)
    client.set_project(project_id)
    client.set_key(api_key)
    return client, database_id, bucket_id


def _load_from_appwrite(client: Client, database_id: str, bucket_id: str) -> GoldBundle:
    """Fetch all Gold Parquet marts, JSON metrics, and audit row concurrently from Appwrite."""
    storage = Storage(client)
    tables_db = TablesDB(client)

    def read_pq(file_id: str) -> pd.DataFrame:
        raw = storage.get_file_download(bucket_id=bucket_id, file_id=file_id)
        return pd.read_parquet(io.BytesIO(raw))

    def read_json(file_id: str) -> dict[str, Any]:
        raw = storage.get_file_download(bucket_id=bucket_id, file_id=file_id)
        if isinstance(raw, dict):
            return raw
        return json.loads(raw.decode("utf-8"))

    def read_audit() -> dict[str, Any]:
        try:
            rows = tables_db.list_rows(
                database_id=database_id,
                table_id="pipeline_runs",
                queries=[Query.order_desc("$createdAt"), Query.limit(1)],
            )
            row_list = rows.rows if hasattr(rows, "rows") else rows.get("rows", [])
            if row_list:
                first = row_list[0]
                return first.data if hasattr(first, "data") else dict(first)
        except AppwriteException:
            return {"status": "audit_unavailable"}
        return {}

    with ThreadPoolExecutor(max_workers=6) as pool:
        f_route = pool.submit(read_pq, "mart_route_kpis")
        f_daily = pool.submit(read_pq, "mart_daily_kpis")
        f_wh = pool.submit(read_pq, "mart_warehouse_inventory")
        f_fc = pool.submit(read_pq, "mart_demand_forecasts")
        f_risk = pool.submit(read_pq, "mart_delay_risk_shap")
        f_eng = pool.submit(read_json, "engine_benchmark")
        f_dag = pool.submit(read_json, "spark_dag_metrics")
        f_mod = pool.submit(read_json, "model_metrics")
        f_audit = pool.submit(read_audit)

        return GoldBundle(
            source="Appwrite Cloud",
            route_kpis=f_route.result(),
            daily_kpis=f_daily.result(),
            warehouse_inventory=f_wh.result(),
            demand_forecasts=f_fc.result(),
            delay_risk_shap=f_risk.result(),
            engine_benchmark=f_eng.result(),
            spark_dag_metrics=f_dag.result(),
            model_metrics=f_mod.result(),
            latest_audit=f_audit.result(),
        )


def _load_from_local(data_dir: Path) -> GoldBundle:
    """Fallback loader reading Gold marts and JSON metrics from local disk."""

    def read_json(name: str) -> dict[str, Any]:
        return json.loads((data_dir / "artifacts" / f"{name}.json").read_text(encoding="utf-8"))

    def read_pq(name: str) -> pd.DataFrame:
        return pd.read_parquet(data_dir / "gold" / f"mart_{name}.parquet")

    return GoldBundle(
        source="Local Parquet",
        route_kpis=read_pq("route_kpis"),
        daily_kpis=read_pq("daily_kpis"),
        warehouse_inventory=read_pq("warehouse_inventory"),
        demand_forecasts=read_pq("demand_forecasts"),
        delay_risk_shap=read_pq("delay_risk_shap"),
        engine_benchmark=read_json("engine_benchmark"),
        spark_dag_metrics=read_json("spark_dag_metrics"),
        model_metrics=read_json("model_metrics"),
        latest_audit={"source": "local_fallback"},
    )


def _validate_and_normalize_bundle(bundle: GoldBundle) -> None:
    """Validate required columns and pre-parse date columns once at load time."""
    problems: list[str] = []
    for table, required in REQUIRED_COLUMNS.items():
        missing = sorted(required - set(getattr(bundle, table).columns))
        if missing:
            problems.append(f"{table}: missing {', '.join(missing)}")
    if problems:
        raise ValueError("Gold data schema mismatch - " + "; ".join(problems))

    bundle.daily_kpis["event_date"] = pd.to_datetime(bundle.daily_kpis["event_date"])
    bundle.demand_forecasts["forecast_date"] = pd.to_datetime(bundle.demand_forecasts["forecast_date"])


def _weighted_mean(df: pd.DataFrame, column: str, weight: str = "shipments_cnt") -> float:
    """Shipment-weighted mean, falling back to a plain mean if weights sum to zero."""
    if df.empty:
        return 0.0
    total = float(df[weight].sum())
    if total <= 0:
        return float(df[column].mean())
    return float((df[column] * df[weight]).sum() / total)


class AppwriteGoldStore:
    """Cached read-only repository powering the dashboard and AI advisor tool functions."""

    def __init__(self, *, prefer_appwrite: bool = True) -> None:
        self._data_dir = Path(os.getenv("DATA_DIR", "data"))
        self.bundle = self._initialize(prefer_appwrite=prefer_appwrite)
        self.regions: list[str] = sorted(self.bundle.route_kpis["region"].dropna().unique().tolist())
        self.warehouses: list[str] = sorted(
            self.bundle.warehouse_inventory["warehouse_id"].dropna().unique().tolist()
        )

    def _initialize(self, *, prefer_appwrite: bool) -> GoldBundle:
        if prefer_appwrite:
            cfg = _build_appwrite_client()
            if cfg is not None:
                try:
                    bundle = _load_from_appwrite(*cfg)
                    _validate_and_normalize_bundle(bundle)
                    return bundle
                except (AppwriteException, OSError, ValueError, KeyError) as exc:
                    logger.warning("Appwrite load failed (%s); falling back to local data.", exc)
        try:
            bundle = _load_from_local(self._data_dir)
            _validate_and_normalize_bundle(bundle)
            return bundle
        except (OSError, ValueError, KeyError) as exc:
            msg = (
                f"Could not load Gold data from Appwrite or from '{self._data_dir}': {exc}. "
                "Check your .env credentials or set DATA_DIR to a folder containing gold/ and artifacts/."
            )
            raise RuntimeError(msg) from exc

    def _normalize_region(self, region: str | None) -> str:
        """Return 'ALL' or the canonical region name; raise ValueError for unknown regions."""
        key = (region or "ALL").strip()
        if key.upper() == "ALL":
            return "ALL"
        lookup = {r.lower(): r for r in self.regions}
        if key.lower() in lookup:
            return lookup[key.lower()]
        valid = ", ".join(["ALL", *self.regions])
        msg = f"Unknown region '{region}'. Valid regions: {valid}."
        raise ValueError(msg)

    def _scope(self, df: pd.DataFrame, region: str | None) -> pd.DataFrame:
        canonical = self._normalize_region(region)
        return df if canonical == "ALL" else df[df["region"] == canonical]

    def get_executive_snapshot(self, region: str = "ALL") -> dict[str, Any]:
        """Return high-level KPIs filtered by region ('ALL' or a specific region)."""
        canonical = self._normalize_region(region)
        routes = self._scope(self.bundle.route_kpis, canonical)
        wh = self._scope(self.bundle.warehouse_inventory, canonical)

        return {
            "data_source": self.bundle.source,
            "region": canonical,
            "total_shipments": int(routes["shipments_cnt"].sum()),
            "otif_pct": round(_weighted_mean(routes, "otif_pct"), 2),
            "avg_delay_min": round(_weighted_mean(routes, "avg_delay_min"), 2),
            "p90_delay_min": round(_weighted_mean(routes, "p90_delay_min"), 2),
            "p99_delay_min": round(_weighted_mean(routes, "p99_delay_min"), 2),
            "total_detention_usd": round(float(routes["detention_cost_usd"].sum()), 2),
            "gps_anomalies": int(routes["gps_anomaly_cnt"].sum()),
            "warehouses_total": len(wh),
            "warehouses_at_stockout_risk": int(wh["stockout_risk"].sum()),
        }

    def get_regional_summary(self) -> list[dict[str, Any]]:
        """Return a side-by-side KPI comparison across all operating regions."""
        rows: list[dict[str, Any]] = []
        for reg in self.regions:
            snap = self.get_executive_snapshot(region=reg)
            rows.append(
                {
                    "region": reg,
                    "shipments_cnt": snap["total_shipments"],
                    "otif_pct": snap["otif_pct"],
                    "avg_delay_min": snap["avg_delay_min"],
                    "p90_delay_min": snap["p90_delay_min"],
                    "total_detention_usd": snap["total_detention_usd"],
                    "gps_anomalies": snap["gps_anomalies"],
                    "warehouses_at_stockout_risk": snap["warehouses_at_stockout_risk"],
                    "warehouses_total": snap["warehouses_total"],
                }
            )
        return sorted(rows, key=lambda r: r["total_detention_usd"], reverse=True)

    def get_worst_routes(
        self, region: str = "ALL", top_n: int = 5, sort_by: str = "avg_delay_min"
    ) -> list[dict[str, Any]]:
        """Return the top-N worst routes ranked by `sort_by` (see ROUTE_SORT_KEYS)."""
        if sort_by not in ROUTE_SORT_KEYS:
            msg = f"Unknown sort_by '{sort_by}'. Valid options: {', '.join(ROUTE_SORT_KEYS)}."
            raise ValueError(msg)
        df = self._scope(self.bundle.route_kpis, region)
        cols = [
            "route_id",
            "region",
            "shipments_cnt",
            "otif_pct",
            "avg_delay_min",
            "p90_delay_min",
            "detention_cost_usd",
            "gps_anomaly_cnt",
        ]
        ranked = df.sort_values(sort_by, ascending=ROUTE_SORT_KEYS[sort_by])
        return ranked.head(max(1, int(top_n)))[cols].to_dict(orient="records")

    def get_stockout_alerts(
        self, region: str = "ALL", top_n: int = 8, *, only_at_risk: bool = False
    ) -> list[dict[str, Any]]:
        """Return warehouses at stockout risk first, then by lowest days of cover."""
        df = self._scope(self.bundle.warehouse_inventory, region)
        if only_at_risk:
            df = df[df["stockout_risk"] == 1]
        cols = [
            "warehouse_id",
            "region",
            "capacity_tier",
            "on_hand_units",
            "avg_demand_30d",
            "safety_stock",
            "reorder_point",
            "days_of_cover",
            "stockout_risk",
        ]
        ranked = df.sort_values(["stockout_risk", "days_of_cover"], ascending=[False, True])
        return ranked.head(max(1, int(top_n)))[cols].to_dict(orient="records")

    def get_carrier_and_weather_risk(self, region: str = "ALL") -> dict[str, Any]:
        """Summarize flagged high-risk shipments by carrier and weather condition."""
        canonical = self._normalize_region(region)
        df = self._scope(self.bundle.delay_risk_shap, canonical)
        if df.empty:
            return {"region": canonical, "by_weather": [], "by_carrier": []}

        by_weather = (
            df.groupby("weather", as_index=False)
            .agg(
                flagged_shipments=("shipment_id", "count"),
                avg_pred_delay_min=("pred_delay_min", "mean"),
                avg_late_prob_pct=("late_prob", lambda s: float(s.mean() * 100.0)),
                detention_cost_usd=("detention_cost_usd", "sum"),
            )
            .sort_values("avg_pred_delay_min", ascending=False)
            .round(2)
            .to_dict(orient="records")
        )
        by_carrier = (
            df.groupby("carrier", as_index=False)
            .agg(
                flagged_shipments=("shipment_id", "count"),
                avg_pred_delay_min=("pred_delay_min", "mean"),
                avg_late_prob_pct=("late_prob", lambda s: float(s.mean() * 100.0)),
                detention_cost_usd=("detention_cost_usd", "sum"),
            )
            .sort_values("avg_pred_delay_min", ascending=False)
            .round(2)
            .to_dict(orient="records")
        )
        return {"region": canonical, "by_weather": by_weather, "by_carrier": by_carrier}

    def get_warehouse_forecast(self, warehouse_id: str) -> dict[str, Any]:
        """Return a 14-day demand forecast summary for a specific warehouse."""
        target = warehouse_id.strip().upper()
        if target not in self.warehouses:
            sample = ", ".join(self.warehouses[:8])
            msg = f"Unknown warehouse '{warehouse_id}'. Example valid IDs: {sample}."
            raise ValueError(msg)

        fc = self.bundle.demand_forecasts
        sub = fc[fc["warehouse_id"] == target].sort_values("forecast_date")
        lgbm = sub[sub["model_name"] == "LightGBM"]
        tft = sub[sub["model_name"] == "PyTorch_TFT"]
        wh_row = self.bundle.warehouse_inventory[
            self.bundle.warehouse_inventory["warehouse_id"] == target
        ].iloc[0]

        summary: dict[str, Any] = {
            "warehouse_id": target,
            "region": str(wh_row["region"]),
            "on_hand_units": float(wh_row["on_hand_units"]),
            "reorder_point": float(wh_row["reorder_point"]),
            "days_of_cover": float(wh_row["days_of_cover"]),
            "stockout_risk": bool(wh_row["stockout_risk"]),
        }
        if not lgbm.empty:
            peak_row = lgbm.loc[lgbm["p50_pred"].idxmax()]
            summary["ml_14d_total_units"] = round(float(lgbm["p50_pred"].sum()), 0)
            summary["ml_daily_avg_units"] = round(float(lgbm["p50_pred"].mean()), 1)
            summary["ml_peak_day"] = pd.Timestamp(peak_row["forecast_date"]).strftime("%Y-%m-%d")
            summary["ml_peak_units"] = round(float(peak_row["p50_pred"]), 1)
        if not tft.empty:
            summary["dl_p10_daily_avg"] = round(float(tft["p10_pred"].mean()), 1)
            summary["dl_p50_daily_avg"] = round(float(tft["p50_pred"].mean()), 1)
            summary["dl_p90_daily_avg"] = round(float(tft["p90_pred"].mean()), 1)
        return summary

    def get_model_performance(self) -> dict[str, Any]:
        """Return ML delay risk, SHAP drivers, DL forecast accuracy, and Spark DAG speedup."""
        return {
            "spark_dag_speedup_x": self.bundle.spark_dag_metrics.get("speedup_x"),
            "ml_delay_risk": self.bundle.model_metrics.get("ml_delay_risk", {}),
            "dl_demand_forecast": self.bundle.model_metrics.get("dl_demand_forecast", {}),
        }