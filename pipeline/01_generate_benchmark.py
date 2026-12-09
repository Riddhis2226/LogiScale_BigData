"""Week 1: Multi-GB Supply Chain Parquet Generator & 3-Way Engine Benchmark.

Generates deterministic, partitioned Zstd Parquet datasets for 50+ warehouses,
routes, drivers, shipments, GPS pings, and daily warehouse inventory snapshots,
then benchmarks Pandas vs. Polars vs. PySpark on load time, aggregation time,
and peak process memory.

Usage:
    uv run python pipeline/01_generate_benchmark.py --scale dev
    uv run python pipeline/01_generate_benchmark.py --scale standard
    uv run python pipeline/01_generate_benchmark.py --scale full
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

SCALE_CONFIGS: dict[str, dict[str, int]] = {
    "dev": {"shipments": 500_000, "chunk_size": 250_000, "days": 180},
    "standard": {"shipments": 5_000_000, "chunk_size": 500_000, "days": 365},
    "full": {"shipments": 15_000_000, "chunk_size": 1_000_000, "days": 730},
}

REGIONS: tuple[str, ...] = ("North", "South", "East", "West", "Central")
CARRIERS: tuple[str, ...] = ("SwiftHaul", "ApexFreight", "VanguardLogi", "MetroCargo", "PrimeLine")
WEATHER_FLAGS: tuple[str, ...] = ("Clear", "Rain", "Fog", "Storm", "Heatwave")
WEATHER_PROBS: tuple[float, ...] = (0.62, 0.18, 0.09, 0.06, 0.05)


def get_rss_mb() -> float:
    """Return current process resident set size in MiB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def build_dimensions(rng: np.random.Generator, out_dir: Path) -> tuple[pa.Table, pa.Table, pa.Table]:
    """Generate static warehouse (52), route (240), and driver (600) dimension tables."""
    out_dir.mkdir(parents=True, exist_ok=True)

    n_warehouses = 52
    wh_ids = [f"WH-{idx:03d}" for idx in range(1, n_warehouses + 1)]
    wh_regions = [REGIONS[idx % len(REGIONS)] for idx in range(n_warehouses)]
    wh_tiers = rng.choice(["Tier-1 Hub", "Tier-2 Regional", "Tier-3 Local"], size=n_warehouses, p=[0.25, 0.45, 0.30])
    wh_capacity = rng.integers(8_000, 45_000, size=n_warehouses, dtype=np.int32)
    wh_lat = rng.uniform(12.0, 32.0, size=n_warehouses).round(4)
    wh_lon = rng.uniform(72.0, 88.0, size=n_warehouses).round(4)

    dim_warehouses = pa.table(
        {
            "warehouse_id": wh_ids,
            "region": wh_regions,
            "capacity_tier": wh_tiers.tolist(),
            "max_capacity_units": wh_capacity,
            "lat": wh_lat,
            "lon": wh_lon,
        }
    )

    n_routes = 240
    route_ids = [f"RT-{idx:04d}" for idx in range(1, n_routes + 1)]
    origin_idx = rng.integers(0, n_warehouses, size=n_routes)
    dest_idx = (origin_idx + rng.integers(1, n_warehouses, size=n_routes)) % n_warehouses
    base_distance_km = rng.uniform(80.0, 1_850.0, size=n_routes).round(1)
    planned_transit_min = (base_distance_km / rng.uniform(42.0, 62.0, size=n_routes) * 60.0).round(1)

    dim_routes = pa.table(
        {
            "route_id": route_ids,
            "origin_warehouse_id": [wh_ids[i] for i in origin_idx],
            "dest_warehouse_id": [wh_ids[i] for i in dest_idx],
            "region": [wh_regions[i] for i in origin_idx],
            "distance_km": base_distance_km,
            "planned_transit_min": planned_transit_min,
        }
    )

    n_drivers = 600
    dim_drivers = pa.table(
        {
            "driver_id": [f"DRV-{idx:04d}" for idx in range(1, n_drivers + 1)],
            "carrier": rng.choice(CARRIERS, size=n_drivers).tolist(),
            "experience_years": rng.integers(1, 20, size=n_drivers, dtype=np.int16),
            "safety_score": rng.uniform(72.0, 99.5, size=n_drivers).round(2),
        }
    )

    pq.write_table(dim_warehouses, out_dir / "dim_warehouses.parquet", compression="zstd")
    pq.write_table(dim_routes, out_dir / "dim_routes.parquet", compression="zstd")
    pq.write_table(dim_drivers, out_dir / "dim_drivers.parquet", compression="zstd")
    return dim_warehouses, dim_routes, dim_drivers


def generate_shipments_parquet(
    rng: np.random.Generator,
    total_rows: int,
    chunk_size: int,
    days: int,
    dim_routes: pa.Table,
    dim_drivers: pa.Table,
    out_dir: Path,
) -> int:
    """Generate multi-million row shipment & GPS telemetry logs in Zstd Parquet chunks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for existing in out_dir.glob("part-*.parquet"):
        existing.unlink()

    route_ids = dim_routes.column("route_id").to_pylist()
    route_regions = dim_routes.column("region").to_pylist()
    route_planned = dim_routes.column("planned_transit_min").to_numpy()
    driver_ids = dim_drivers.column("driver_id").to_pylist()

    n_routes = len(route_ids)
    n_drivers = len(driver_ids)
    end_date = np.datetime64("2026-12-01", "D")
    start_date = end_date - np.timedelta64(days, "D")

    written = 0
    part_idx = 0
    while written < total_rows:
        n = min(chunk_size, total_rows - written)
        day_offsets = rng.integers(0, days, size=n)
        event_dates = (start_date + day_offsets.astype("timedelta64[D]")).astype("datetime64[D]")

        r_idx = rng.integers(0, n_routes, size=n)
        d_idx = rng.integers(0, n_drivers, size=n)
        weather_idx = rng.choice(len(WEATHER_FLAGS), size=n, p=WEATHER_PROBS)

        weather_penalty = np.array([0.0, 18.0, 25.0, 58.0, 12.0], dtype=np.float32)[weather_idx]
        base_noise = rng.normal(loc=4.0, scale=16.0, size=n).astype(np.float32)
        tail_shock = rng.exponential(scale=12.0, size=n).astype(np.float32) * (rng.random(n) < 0.14)
        delay_min = np.clip(base_noise + weather_penalty + tail_shock, -30.0, 480.0).round(2)

        planned_min = route_planned[r_idx].astype(np.float32)
        actual_min = np.maximum(15.0, planned_min + delay_min).round(2)
        gps_ping_count = rng.integers(12, 180, size=n, dtype=np.int16)
        anomaly_mask = rng.random(n) < 0.015
        gps_ping_count = np.where(anomaly_mask, rng.integers(0, 3, size=n, dtype=np.int16), gps_ping_count)

        detention_cost = np.where(delay_min > 30.0, (delay_min - 30.0) * 1.45, 0.0).astype(np.float32).round(2)
        ship_ids = np.arange(written + 1, written + n + 1, dtype=np.int64)

        table = pa.table(
            {
                "shipment_id": ship_ids,
                "event_date": pa.array(event_dates),
                "route_id": pa.array([route_ids[i] for i in r_idx], type=pa.string()),
                "driver_id": pa.array([driver_ids[i] for i in d_idx], type=pa.string()),
                "region": pa.array([route_regions[i] for i in r_idx], type=pa.string()),
                "weather": pa.array([WEATHER_FLAGS[i] for i in weather_idx], type=pa.string()),
                "planned_transit_min": planned_min,
                "actual_transit_min": actual_min,
                "delay_min": delay_min,
                "gps_ping_count": gps_ping_count,
                "detention_cost_usd": detention_cost,
                "units_shipped": rng.integers(20, 450, size=n, dtype=np.int16),
            }
        )

        pq.write_table(table, out_dir / f"part-{part_idx:04d}.parquet", compression="zstd")
        written += n
        part_idx += 1

    return written


def generate_inventory_parquet(
    rng: np.random.Generator,
    days: int,
    dim_warehouses: pa.Table,
    out_path: Path,
) -> int:
    """Generate daily demand and inventory levels across all 52 warehouses for TFT & SMA."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wh_ids = dim_warehouses.column("warehouse_id").to_pylist()
    wh_regions = dim_warehouses.column("region").to_pylist()
    wh_caps = dim_warehouses.column("max_capacity_units").to_numpy()

    end_date = np.datetime64("2026-12-01", "D")
    dates = np.arange(end_date - np.timedelta64(days, "D"), end_date, dtype="datetime64[D]")

    date_chunks: list[np.ndarray] = []
    wh_chunks: list[str] = []
    reg_chunks: list[str] = []
    demand_chunks: list[np.ndarray] = []
    on_hand_chunks: list[np.ndarray] = []
    lead_chunks: list[np.ndarray] = []

    day_nums = np.arange(days, dtype=np.float64)
    weekly = 1.0 + 0.16 * np.sin(2.0 * np.pi * day_nums / 7.0)

    for idx, wh_id in enumerate(wh_ids):
        base_demand = float(wh_caps[idx]) * 0.045
        yearly = 1.0 + 0.22 * np.sin(2.0 * np.pi * day_nums / 365.25 + idx * 0.2)
        noise = rng.normal(0.0, base_demand * 0.08, size=days)
        demand = np.maximum(50.0, base_demand * weekly * yearly + noise).round(1)
        on_hand = np.maximum(
            100.0,
            wh_caps[idx] * rng.uniform(0.35, 0.78, size=days) - demand * rng.uniform(0.5, 2.2, size=days),
        ).round(1)
        lead_time = rng.uniform(2.0, 6.5, size=days).round(2)

        date_chunks.append(dates)
        wh_chunks.extend([wh_id] * days)
        reg_chunks.extend([wh_regions[idx]] * days)
        demand_chunks.append(demand.astype(np.float32))
        on_hand_chunks.append(on_hand.astype(np.float32))
        lead_chunks.append(lead_time.astype(np.float32))

    inv_table = pa.table(
        {
            "event_date": pa.array(np.concatenate(date_chunks), type=pa.date32()),
            "warehouse_id": pa.array(wh_chunks, type=pa.string()),
            "region": pa.array(reg_chunks, type=pa.string()),
            "daily_demand": pa.array(np.concatenate(demand_chunks), type=pa.float32()),
            "on_hand_units": pa.array(np.concatenate(on_hand_chunks), type=pa.float32()),
            "avg_lead_time_days": pa.array(np.concatenate(lead_chunks), type=pa.float32()),
        }
    )
    pq.write_table(inv_table, out_path, compression="zstd")
    return inv_table.num_rows


def benchmark_pandas(shipments_dir: Path) -> dict[str, Any]:
    """Benchmark Pandas full read and route-level aggregation."""
    start_rss = get_rss_mb()
    t0 = time.perf_counter()
    try:
        df = pd.read_parquet(shipments_dir)
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        summary = df.groupby("route_id", observed=True).agg(
            shipments=("shipment_id", "count"),
            avg_delay=("delay_min", "mean"),
            total_detention=("detention_cost_usd", "sum"),
        )
        t_agg = time.perf_counter() - t1
        peak_delta = max(0.0, get_rss_mb() - start_rss)
        rows = len(df)
        routes = len(summary)
        del df, summary
        return {
            "engine": "Pandas",
            "status": "ok",
            "row_count": rows,
            "route_groups": routes,
            "load_sec": round(t_load, 3),
            "agg_sec": round(t_agg, 3),
            "total_sec": round(t_load + t_agg, 3),
            "ram_delta_mb": round(peak_delta, 1),
        }
    except MemoryError:
        return {
            "engine": "Pandas",
            "status": "oom",
            "row_count": 0,
            "route_groups": 0,
            "load_sec": None,
            "agg_sec": None,
            "total_sec": None,
            "ram_delta_mb": round(get_rss_mb() - start_rss, 1),
        }


def benchmark_polars(shipments_dir: Path) -> dict[str, Any]:
    """Benchmark Polars lazy scan + streaming route-level aggregation."""
    start_rss = get_rss_mb()
    glob_path = str(shipments_dir / "part-*.parquet")
    t0 = time.perf_counter()
    lf = pl.scan_parquet(glob_path)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    summary = (
        lf.group_by("route_id")
        .agg(
            pl.len().alias("shipments"),
            pl.col("delay_min").mean().alias("avg_delay"),
            pl.col("detention_cost_usd").sum().alias("total_detention"),
        )
        .collect(engine="streaming")
    )
    t_agg = time.perf_counter() - t1
    peak_delta = max(0.0, get_rss_mb() - start_rss)
    total_rows = int(summary["shipments"].sum())

    return {
        "engine": "Polars",
        "status": "ok",
        "row_count": total_rows,
        "route_groups": summary.height,
        "load_sec": round(t_load, 3),
        "agg_sec": round(t_agg, 3),
        "total_sec": round(t_load + t_agg, 3),
        "ram_delta_mb": round(peak_delta, 1),
    }


def benchmark_pyspark(shipments_dir: Path) -> dict[str, Any]:
    """Benchmark PySpark distributed DataFrame scan + AQE route-level aggregation."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    start_rss = get_rss_mb()
    spark = (
        SparkSession.builder.appName("LogiScale-Week1-Benchmark")
        .master("local[*]")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", os.getenv("SPARK_SHUFFLE_PARTITIONS", "16"))
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        t0 = time.perf_counter()
        df = spark.read.parquet(str(shipments_dir))
        t_load = time.perf_counter() - t0

        t1 = time.perf_counter()
        summary = (
            df.groupBy("route_id")
            .agg(
                F.count("shipment_id").alias("shipments"),
                F.avg("delay_min").alias("avg_delay"),
                F.sum("detention_cost_usd").alias("total_detention"),
            )
            .collect()
        )
        t_agg = time.perf_counter() - t1
        total_rows = sum(int(row["shipments"]) for row in summary)
        peak_delta = max(0.0, get_rss_mb() - start_rss)

        return {
            "engine": "PySpark",
            "status": "ok",
            "row_count": total_rows,
            "route_groups": len(summary),
            "load_sec": round(t_load, 3),
            "agg_sec": round(t_agg, 3),
            "total_sec": round(t_load + t_agg, 3),
            "ram_delta_mb": round(peak_delta, 1),
        }
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="LogiScale BigData Week 1 Generator & Benchmark")
    parser.add_argument(
        "--scale",
        choices=tuple(SCALE_CONFIGS),
        default="dev",
        help="Dataset scale: dev (500K), standard (5M), full (15M rows)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--skip-generate", action="store_true", help="Run benchmark on existing Parquet files")
    args = parser.parse_args()

    cfg = SCALE_CONFIGS[args.scale]
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    bronze_dir = data_dir / "bronze"
    shipments_dir = bronze_dir / "shipments"
    artifacts_dir = data_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_generate:
        print(f"[Week 1] Generating '{args.scale}' dataset ({cfg['shipments']:,} shipments, {cfg['days']} days)...")
        rng = np.random.default_rng(args.seed)
        dim_wh, dim_rt, dim_drv = build_dimensions(rng, bronze_dir / "dim_static")
        n_ship = generate_shipments_parquet(
            rng=rng,
            total_rows=cfg["shipments"],
            chunk_size=cfg["chunk_size"],
            days=cfg["days"],
            dim_routes=dim_rt,
            dim_drivers=dim_drv,
            out_dir=shipments_dir,
        )
        n_inv = generate_inventory_parquet(
            rng=rng,
            days=cfg["days"],
            dim_warehouses=dim_wh,
            out_path=bronze_dir / "inventory_snapshots" / "inventory_daily.parquet",
        )
        size_mb = sum(p.stat().st_size for p in shipments_dir.glob("*.parquet")) / (1024 * 1024)
        print(f"[Week 1] Wrote {n_ship:,} shipments ({size_mb:.1f} MB Zstd Parquet) & {n_inv:,} inventory rows.")

    print("[Week 1] Running 3-way benchmark: Pandas vs. Polars vs. PySpark...")
    results = [
        benchmark_pandas(shipments_dir),
        benchmark_polars(shipments_dir),
        benchmark_pyspark(shipments_dir),
    ]

    payload = {
        "run_utc": datetime.now(UTC).isoformat(),
        "scale": args.scale,
        "results": results,
    }
    out_json = artifacts_dir / "engine_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nEngine Benchmark Summary:")
    print(f"{'Engine':<10} {'Status':<8} {'Rows':>12} {'Load(s)':>9} {'Agg(s)':>9} {'Total(s)':>10} {'RAM Δ(MB)':>11}")
    for r in results:
        load_s = f"{r['load_sec']:.3f}" if r["load_sec"] is not None else "OOM"
        agg_s = f"{r['agg_sec']:.3f}" if r["agg_sec"] is not None else "OOM"
        tot_s = f"{r['total_sec']:.3f}" if r["total_sec"] is not None else "OOM"
        print(
            f"{r['engine']:<10} {r['status']:<8} {r['row_count']:>12,} "
            f"{load_s:>9} {agg_s:>9} {tot_s:>10} {r['ram_delta_mb']:>11.1f}"
        )
    print(f"\nSaved benchmark report -> {out_json}")


if __name__ == "__main__":
    main()