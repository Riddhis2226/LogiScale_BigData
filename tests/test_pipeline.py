"""Week 4: Automated pytest suite for LogiScale BigData Gold marts, ML/DL gates, and Store."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from src.appwrite_store import AppwriteGoldStore

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))


@pytest.fixture(scope="module")
def local_store() -> AppwriteGoldStore:
    """Load Gold marts from local Parquet for fast, offline deterministic tests."""
    return AppwriteGoldStore(prefer_appwrite=False)


def test_gold_marts_non_empty_and_clean(local_store: AppwriteGoldStore) -> None:
    """All 5 Gold marts must exist, be non-empty, and have zero nulls on primary keys."""
    b = local_store.bundle
    assert len(b.route_kpis) == 240
    assert len(b.warehouse_inventory) == 52
    assert len(b.daily_kpis) > 0
    assert len(b.demand_forecasts) == 52 * 14 * 3
    assert len(b.delay_risk_shap) == 500

    assert b.route_kpis["route_id"].isna().sum() == 0
    assert b.warehouse_inventory["warehouse_id"].isna().sum() == 0
    assert b.demand_forecasts[["warehouse_id", "model_name", "p50_pred"]].isna().sum().sum() == 0


def test_shipment_row_parity_matches_benchmark(local_store: AppwriteGoldStore) -> None:
    """Gold route aggregation must preserve 100% of Bronze shipment rows."""
    bench_path = DATA_DIR / "artifacts" / "engine_benchmark.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    pyspark_row = next(r for r in bench["results"] if r["engine"] == "PySpark")
    expected_rows = int(pyspark_row["row_count"])

    gold_total = int(local_store.bundle.route_kpis["shipments_cnt"].sum())
    assert gold_total == expected_rows


def test_spark_aqe_dag_optimization_improved(local_store: AppwriteGoldStore) -> None:
    """Optimized Spark AQE + Broadcast Join DAG must eliminate SortMergeJoins and be faster."""
    dag = local_store.bundle.spark_dag_metrics
    assert dag["optimized"]["aqe_enabled"] is True
    assert dag["optimized"]["sort_merge_joins"] == 0
    assert dag["optimized"]["broadcast_joins"] > 0
    assert dag["speedup_x"] > 1.0


def test_ml_and_dl_quality_gates(local_store: AppwriteGoldStore) -> None:
    """Verify ML ROC-AUC, LightGBM WMAPE improvement over SMA, and TFT quantile ordering."""
    metrics = local_store.bundle.model_metrics
    ml = metrics["ml_delay_risk"]
    dl = metrics["dl_demand_forecast"]["models"]

    assert ml["lgbm_roc_auc"] >= 0.65
    assert dl["LightGBM"]["wmape_pct"] < dl["SMA_7D"]["wmape_pct"]
    assert dl["PyTorch_TFT"]["coverage_80_pct"] >= 65.0

    # Quantile monotonicity check: P10 <= P50 <= P90 across all forecasts
    fc = local_store.bundle.demand_forecasts
    assert (fc["p10_pred"] <= fc["p50_pred"] + 1e-6).all()
    assert (fc["p50_pred"] <= fc["p90_pred"] + 1e-6).all()


def test_store_query_helpers(local_store: AppwriteGoldStore) -> None:
    """Verify executive snapshot, worst routes, and stockout alert queries for Dash & Gemini."""
    snap = local_store.get_executive_snapshot("ALL")
    assert snap["total_shipments"] > 0
    assert 0.0 <= snap["otif_pct"] <= 100.0
    assert snap["warehouses_total"] == 52

    worst = local_store.get_worst_routes("ALL", top_n=3)
    assert len(worst) == 3
    assert worst[0]["avg_delay_min"] >= worst[1]["avg_delay_min"] >= worst[2]["avg_delay_min"]

    alerts = local_store.get_stockout_alerts("ALL", top_n=5)
    assert len(alerts) == 5
    assert alerts[0]["days_of_cover"] <= alerts[-1]["days_of_cover"]


def test_safety_stock_math_positive(local_store: AppwriteGoldStore) -> None:
    """Verify Safety Stock and Reorder Point columns are non-negative and ROP >= Safety Stock."""
    wh: pd.DataFrame = local_store.bundle.warehouse_inventory
    assert (wh["safety_stock"] >= 0.0).all()
    assert (wh["reorder_point"] >= wh["safety_stock"]).all()