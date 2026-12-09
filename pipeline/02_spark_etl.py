"""Week 2: Distributed PySpark Silver-to-Gold ETL, Window Functions & AQE DAG Tuning.

Reads the Bronze Parquet lake (5M+ shipments, dimensions, warehouse inventory),
benchmarks an unoptimized Spark DAG vs. an AQE + Broadcast Join DAG, computes
OTIF, p90/p99 delay tails, rolling 7d/30d Window Functions, and dynamic Safety
Stock / Reorder Points, and writes validated Gold Parquet marts plus an ML sample.

Usage:
    uv run python pipeline/02_spark_etl.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


def configure_windows_spark_env() -> None:
    """Ensure PySpark finds Python and Windows Hadoop binaries automatically."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if os.name == "nt":
        hadoop_home = Path(os.environ.setdefault("HADOOP_HOME", r"C:\hadoop"))
        hadoop_bin = str(hadoop_home / "bin")
        current_path = os.environ.get("PATH", "")
        if hadoop_bin.lower() not in current_path.lower():
            os.environ["PATH"] = f"{hadoop_bin};{current_path}"


def build_spark(app_name: str, *, optimized: bool) -> SparkSession:
    """Create either a baseline (unoptimized) or AQE-tuned local SparkSession."""
    builder = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
    )
    if optimized:
        builder = (
            builder.config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
            .config("spark.sql.adaptive.skewJoin.enabled", "true")
            .config("spark.sql.autoBroadcastJoinThreshold", str(10 * 1024 * 1024))
            .config("spark.sql.shuffle.partitions", os.getenv("SPARK_SHUFFLE_PARTITIONS", "16"))
        )
    else:
        builder = (
            builder.config("spark.sql.adaptive.enabled", "false")
            .config("spark.sql.autoBroadcastJoinThreshold", "-1")
            .config("spark.sql.shuffle.partitions", "200")
        )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def physical_plan_text(df: DataFrame) -> str:
    """Extract Spark's physical execution plan string for DAG inspection."""
    return str(df._jdf.queryExecution().executedPlan().toString())


def run_dag_comparison(bronze_dir: Path) -> dict[str, Any]:
    """Compare unoptimized SortMergeJoin (200 partitions) vs. AQE + BroadcastJoin."""
    shipments_path = str(bronze_dir / "shipments")
    routes_path = str(bronze_dir / "dim_static" / "dim_routes.parquet")
    drivers_path = str(bronze_dir / "dim_static" / "dim_drivers.parquet")

    # 1. Baseline: AQE disabled, broadcast disabled, default 200 shuffle partitions
    spark_base = build_spark("LogiScale-DAG-Baseline", optimized=False)
    try:
        ship = spark_base.read.parquet(shipments_path)
        routes = spark_base.read.parquet(routes_path).select("route_id", "distance_km")
        drivers = spark_base.read.parquet(drivers_path).select("driver_id", "carrier")

        t0 = time.perf_counter()
        base_df = (
            ship.join(routes, on="route_id", how="inner")
            .join(drivers, on="driver_id", how="inner")
            .groupBy("region", "carrier")
            .agg(
                F.count("shipment_id").alias("shipments"),
                F.avg("delay_min").alias("avg_delay"),
                F.sum("detention_cost_usd").alias("detention_usd"),
            )
        )
        base_rows = base_df.collect()
        base_sec = round(time.perf_counter() - t0, 3)
        base_plan = physical_plan_text(base_df)
    finally:
        spark_base.stop()

    # 2. Optimized: AQE + partition coalescing + explicit broadcast joins
    spark_opt = build_spark("LogiScale-DAG-Optimized", optimized=True)
    try:
        ship = spark_opt.read.parquet(shipments_path)
        routes = spark_opt.read.parquet(routes_path).select("route_id", "distance_km")
        drivers = spark_opt.read.parquet(drivers_path).select("driver_id", "carrier")

        t0 = time.perf_counter()
        opt_df = (
            ship.join(F.broadcast(routes), on="route_id", how="inner")
            .join(F.broadcast(drivers), on="driver_id", how="inner")
            .groupBy("region", "carrier")
            .agg(
                F.count("shipment_id").alias("shipments"),
                F.avg("delay_min").alias("avg_delay"),
                F.sum("detention_cost_usd").alias("detention_usd"),
            )
        )
        opt_rows = opt_df.collect()
        opt_sec = round(time.perf_counter() - t0, 3)
        opt_plan = physical_plan_text(opt_df)
    finally:
        spark_opt.stop()

    speedup = round(base_sec / opt_sec, 2) if opt_sec > 0 else 1.0
    return {
        "run_utc": datetime.now(UTC).isoformat(),
        "baseline": {
            "aqe_enabled": False,
            "shuffle_partitions": 200,
            "broadcast_joins": base_plan.count("BroadcastHashJoin"),
            "sort_merge_joins": base_plan.count("SortMergeJoin"),
            "exchange_stages": base_plan.count("Exchange "),
            "elapsed_sec": base_sec,
            "result_groups": len(base_rows),
        },
        "optimized": {
            "aqe_enabled": True,
            "shuffle_partitions": int(os.getenv("SPARK_SHUFFLE_PARTITIONS", "16")),
            "broadcast_joins": opt_plan.count("BroadcastHashJoin"),
            "sort_merge_joins": opt_plan.count("SortMergeJoin"),
            "exchange_stages": opt_plan.count("Exchange "),
            "elapsed_sec": opt_sec,
            "result_groups": len(opt_rows),
        },
        "speedup_x": speedup,
    }


def write_spark_df_to_parquet(df: DataFrame, out_path: Path) -> int:
    """Write a compact Gold Spark DataFrame to a single Zstd Parquet file via PyArrow."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = df.toPandas()
    table = pa.Table.from_pandas(pdf, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return len(pdf)


def run_gold_etl(bronze_dir: Path, silver_dir: Path, gold_dir: Path) -> dict[str, int]:
    """Run full Silver-to-Gold PySpark transformations, Window Functions & ML sampling."""
    spark = build_spark("LogiScale-Week2-Gold-ETL", optimized=True)
    try:
        ship = spark.read.parquet(str(bronze_dir / "shipments"))
        dim_routes = spark.read.parquet(str(bronze_dir / "dim_static" / "dim_routes.parquet"))
        dim_drivers = spark.read.parquet(str(bronze_dir / "dim_static" / "dim_drivers.parquet"))
        dim_wh = spark.read.parquet(str(bronze_dir / "dim_static" / "dim_warehouses.parquet"))
        inv = spark.read.parquet(str(bronze_dir / "inventory_snapshots" / "inventory_daily.parquet"))

        total_bronze_shipments = ship.count()

        # Enrich shipments with broadcast dimension joins
        enriched = (
            ship.join(
                F.broadcast(
                    dim_routes.select(
                        "route_id",
                        "origin_warehouse_id",
                        "dest_warehouse_id",
                        "distance_km",
                    )
                ),
                on="route_id",
                how="left",
            )
            .join(
                F.broadcast(dim_drivers),
                on="driver_id",
                how="left",
            )
            .withColumn("is_otif", F.when(F.col("delay_min") <= 15.0, 1.0).otherwise(0.0))
            .withColumn("is_gps_anomaly", F.when(F.col("gps_ping_count") <= 2, 1).otherwise(0))
        )

        # Gold Mart 1: Route-level KPIs (summary across all shipments + OTIF + p90/p99 tails)
        mart_route_summary = (
            enriched.groupBy("route_id", "region", "origin_warehouse_id", "dest_warehouse_id", "distance_km")
            .agg(
                F.count("shipment_id").alias("shipments_cnt"),
                F.round(F.avg("is_otif") * 100.0, 2).alias("otif_pct"),
                F.round(F.avg("delay_min"), 2).alias("avg_delay_min"),
                F.round(F.percentile_approx("delay_min", 0.90), 2).alias("p90_delay_min"),
                F.round(F.percentile_approx("delay_min", 0.99), 2).alias("p99_delay_min"),
                F.round(F.sum("detention_cost_usd"), 2).alias("detention_cost_usd"),
                F.sum("is_gps_anomaly").alias("gps_anomaly_cnt"),
            )
            .orderBy(F.desc("avg_delay_min"))
        )

        # Gold Mart 2: Daily regional time-series with Spark Window Functions (7d & 30d rolling)
        daily_region = (
            enriched.groupBy("event_date", "region")
            .agg(
                F.count("shipment_id").alias("shipments_cnt"),
                F.round(F.avg("is_otif") * 100.0, 2).alias("otif_pct"),
                F.round(F.avg("delay_min"), 2).alias("avg_delay_min"),
                F.round(F.percentile_approx("delay_min", 0.90), 2).alias("p90_delay_min"),
                F.round(F.sum("detention_cost_usd"), 2).alias("detention_cost_usd"),
            )
        )
        win_7d = Window.partitionBy("region").orderBy("event_date").rowsBetween(-6, 0)
        win_30d = Window.partitionBy("region").orderBy("event_date").rowsBetween(-29, 0)
        win_cum = Window.partitionBy("region").orderBy("event_date").rowsBetween(Window.unboundedPreceding, 0)

        mart_daily_kpis = (
            daily_region.withColumn("rolling_7d_delay", F.round(F.avg("avg_delay_min").over(win_7d), 2))
            .withColumn("rolling_30d_delay", F.round(F.avg("avg_delay_min").over(win_30d), 2))
            .withColumn("cum_detention_usd", F.round(F.sum("detention_cost_usd").over(win_cum), 2))
            .orderBy("event_date", "region")
        )

        # Gold Mart 3: Warehouse inventory health with Window Functions, Safety Stock & ROP
        wh_win_30d = Window.partitionBy("warehouse_id").orderBy("event_date").rowsBetween(-29, 0)
        wh_latest_win = Window.partitionBy("warehouse_id").orderBy(F.desc("event_date"))

        inv_metrics = (
            inv.withColumn("avg_demand_30d", F.round(F.avg("daily_demand").over(wh_win_30d), 1))
            .withColumn("std_demand_30d", F.round(F.coalesce(F.stddev("daily_demand").over(wh_win_30d), F.lit(0.0)), 1))
            .withColumn(
                "safety_stock",
                F.round(F.lit(1.645) * F.col("std_demand_30d") * F.sqrt(F.col("avg_lead_time_days")), 1),
            )
            .withColumn(
                "reorder_point",
                F.round(F.col("avg_demand_30d") * F.col("avg_lead_time_days") + F.col("safety_stock"), 1),
            )
            .withColumn(
                "days_of_cover",
                F.round(F.col("on_hand_units") / F.greatest(F.col("avg_demand_30d"), F.lit(1.0)), 2),
            )
            .withColumn("stockout_risk", F.col("on_hand_units") < F.col("reorder_point"))
            .withColumn("rn", F.row_number().over(wh_latest_win))
        )

        mart_warehouse_inventory = (
            inv_metrics.filter(F.col("rn") == 1)
            .drop("rn")
            .join(
                F.broadcast(dim_wh.select("warehouse_id", "capacity_tier", "max_capacity_units", "lat", "lon")),
                on="warehouse_id",
                how="left",
            )
            .orderBy("days_of_cover")
        )

        # Silver ML sample (~200K rows) for fast Week 2 LightGBM + SHAP + Isolation Forest
        sample_frac = min(1.0, 200_000.0 / max(1, total_bronze_shipments))
        ml_sample = (
            enriched.sample(withReplacement=False, fraction=sample_frac, seed=42)
            .withColumn("day_of_week", F.dayofweek("event_date"))
            .withColumn("month", F.month("event_date"))
            .withColumn("is_late", F.when(F.col("delay_min") > 15.0, 1).otherwise(0))
            .select(
                "shipment_id",
                "event_date",
                "route_id",
                "region",
                "carrier",
                "weather",
                "distance_km",
                "planned_transit_min",
                "experience_years",
                "safety_score",
                "gps_ping_count",
                "units_shipped",
                "day_of_week",
                "month",
                "delay_min",
                "is_late",
                "is_gps_anomaly",
                "detention_cost_usd",
            )
        )

        # Parity check: total shipments preserved across Gold route aggregation
        gold_total_shipments = int(mart_route_summary.agg(F.sum("shipments_cnt")).collect()[0][0])
        if gold_total_shipments != total_bronze_shipments:
            msg = f"Row parity mismatch: bronze={total_bronze_shipments}, gold={gold_total_shipments}"
            raise ValueError(msg)

        counts = {
            "bronze_shipments": total_bronze_shipments,
            "gold_shipments_verified": gold_total_shipments,
            "mart_route_kpis": write_spark_df_to_parquet(mart_route_summary, gold_dir / "mart_route_kpis.parquet"),
            "mart_daily_kpis": write_spark_df_to_parquet(mart_daily_kpis, gold_dir / "mart_daily_kpis.parquet"),
            "mart_warehouse_inventory": write_spark_df_to_parquet(
                mart_warehouse_inventory, gold_dir / "mart_warehouse_inventory.parquet"
            ),
            "ml_shipments_sample": write_spark_df_to_parquet(
                ml_sample, silver_dir / "ml_shipments_sample.parquet"
            ),
        }
        return counts
    finally:
        spark.stop()


def main() -> None:
    configure_windows_spark_env()

    data_dir = Path(os.getenv("DATA_DIR", "data"))
    bronze_dir = data_dir / "bronze"
    silver_dir = data_dir / "silver"
    gold_dir = data_dir / "gold"
    artifacts_dir = data_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("[Week 2] Step 1/2: Running Spark DAG comparison (Baseline vs. AQE + Broadcast Joins)...")
    dag_metrics = run_dag_comparison(bronze_dir)
    dag_path = artifacts_dir / "spark_dag_metrics.json"
    dag_path.write_text(json.dumps(dag_metrics, indent=2), encoding="utf-8")

    b = dag_metrics["baseline"]
    o = dag_metrics["optimized"]
    print(
        f"  Baseline  (AQE=False, 200 parts): {b['elapsed_sec']:.3f}s | "
        f"SortMergeJoins={b['sort_merge_joins']} | BroadcastJoins={b['broadcast_joins']} | Exchanges={b['exchange_stages']}"
    )
    print(
        f"  Optimized (AQE=True,  {o['shuffle_partitions']:>3} parts): {o['elapsed_sec']:.3f}s | "
        f"SortMergeJoins={o['sort_merge_joins']} | BroadcastJoins={o['broadcast_joins']} | Exchanges={o['exchange_stages']}"
    )
    print(f"  Speedup: {dag_metrics['speedup_x']}x  (saved -> {dag_path})\n")

    print("[Week 2] Step 2/2: Building Gold Marts with Broadcast Joins & Window Functions...")
    t0 = time.perf_counter()
    counts = run_gold_etl(bronze_dir, silver_dir, gold_dir)
    elapsed = round(time.perf_counter() - t0, 2)

    print(f"\nWeek 2 Gold ETL Complete in {elapsed}s (100% Row Parity Verified):")
    for name, count in counts.items():
        print(f"  {name:<26}: {count:>12,}")


if __name__ == "__main__":
    main()