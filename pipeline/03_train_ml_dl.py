"""Week 2 (Part 2): ML Delay Risk + SHAP + Isolation Forest + PyTorch TFT Forecasting.

Trains and evaluates:
  1. LightGBM Classifier & Regressor for ETA delay risk + SHAP feature attribution
  2. Isolation Forest for GPS / route anomaly detection
  3. 3-way 14-day warehouse demand forecast benchmark across all 52 warehouses:
     SMA (Baseline) vs. LightGBM (ML) vs. PyTorch Temporal Fusion Transformer (DL)

Outputs:
  - data/gold/mart_delay_risk_shap.parquet
  - data/gold/mart_demand_forecasts.parquet
  - data/artifacts/model_metrics.json

Usage:
    uv run python pipeline/03_train_ml_dl.py
"""

from __future__ import annotations

import json
import os
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shap
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MQLoss
from neuralforecast.models import TFT
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score, root_mean_squared_error

warnings.filterwarnings("ignore", category=UserWarning)

HORIZON = 14
CAT_COLS: tuple[str, ...] = ("region", "carrier", "weather")
ML_FEATURES: tuple[str, ...] = (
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
)


def wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Mean Absolute Percentage Error (%)."""
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return 0.0
    return round(float(np.sum(np.abs(y_true - y_pred)) / denom) * 100.0, 2)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Quantile pinball loss at quantile q in (0, 1)."""
    diff = y_true - y_pred
    return round(float(np.mean(np.maximum(q * diff, (q - 1.0) * diff))), 3)


def write_parquet(df: pd.DataFrame, out_path: Path) -> int:
    """Write a pandas DataFrame to Zstd Parquet via PyArrow."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return len(df)


def train_ml_delay_and_anomalies(
    sample_path: Path,
    gold_out: Path,
) -> dict[str, Any]:
    """Train LightGBM delay risk models, SHAP drivers, and Isolation Forest anomalies."""
    df = pd.read_parquet(sample_path)
    df["event_date"] = pd.to_datetime(df["event_date"])
    df = df.sort_values("event_date").reset_index(drop=True)

    for col in CAT_COLS:
        df[col] = df[col].astype("category")

    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    x_train = train_df[list(ML_FEATURES)]
    x_test = test_df[list(ML_FEATURES)]

    # 1. LightGBM Classifier (Late > 15 min)
    clf = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.06,
        num_leaves=31,
        subsample_for_bin=100_000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(x_train, train_df["is_late"])
    late_prob = clf.predict_proba(x_test)[:, 1]
    late_pred = (late_prob >= 0.50).astype(int)

    # 2. LightGBM Regressor (Delay minutes)
    reg = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.06,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    reg.fit(x_train, train_df["delay_min"])
    pred_delay = reg.predict(x_test)

    # 3. Isolation Forest (GPS & route anomalies)
    iso_cols = ["delay_min", "gps_ping_count", "planned_transit_min", "detention_cost_usd"]
    iso = IsolationForest(n_estimators=120, contamination=0.02, random_state=42, n_jobs=-1)
    iso.fit(train_df[iso_cols])
    iso_score = -iso.decision_function(test_df[iso_cols])
    iso_flag = (iso.predict(test_df[iso_cols]) == -1).astype(int)

    # 4. SHAP feature attribution on top 500 highest-risk / anomalous test shipments
    test_df["late_prob"] = np.round(late_prob, 4)
    test_df["pred_delay_min"] = np.round(pred_delay, 2)
    test_df["anomaly_score"] = np.round(iso_score, 4)
    test_df["iso_anomaly_flag"] = iso_flag

    top_risk = (
        test_df.sort_values(["late_prob", "anomaly_score"], ascending=[False, False])
        .head(500)
        .copy()
    )

    explainer = shap.TreeExplainer(reg)
    shap_vals = explainer.shap_values(top_risk[list(ML_FEATURES)])
    abs_mean_shap = np.abs(shap_vals).mean(axis=0)
    global_shap = {
        feat: round(float(val), 3)
        for feat, val in sorted(
            zip(ML_FEATURES, abs_mean_shap, strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    top_driver_idx = np.argmax(np.abs(shap_vals), axis=1)
    top_risk["top_shap_driver"] = [ML_FEATURES[i] for i in top_driver_idx]
    top_risk["risk_tier"] = np.where(
        top_risk["late_prob"] >= 0.75,
        "Critical",
        np.where(top_risk["late_prob"] >= 0.45, "High", "Moderate"),
    )

    out_cols = [
        "shipment_id",
        "event_date",
        "route_id",
        "region",
        "carrier",
        "weather",
        "delay_min",
        "pred_delay_min",
        "late_prob",
        "anomaly_score",
        "iso_anomaly_flag",
        "is_gps_anomaly",
        "detention_cost_usd",
        "risk_tier",
        "top_shap_driver",
    ]
    export_df = top_risk[out_cols].copy()
    for col in CAT_COLS:
        export_df[col] = export_df[col].astype(str)
    export_df["event_date"] = export_df["event_date"].dt.strftime("%Y-%m-%d")

    n_saved = write_parquet(export_df, gold_out)
    return {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "exported_risk_rows": n_saved,
        "lgbm_roc_auc": round(float(roc_auc_score(test_df["is_late"], late_prob)), 4),
        "lgbm_f1": round(float(f1_score(test_df["is_late"], late_pred)), 4),
        "lgbm_delay_mae_min": round(float(mean_absolute_error(test_df["delay_min"], pred_delay)), 2),
        "lgbm_delay_rmse_min": round(float(root_mean_squared_error(test_df["delay_min"], pred_delay)), 2),
        "iso_anomalies_flagged": int(iso_flag.sum()),
        "global_shap_importance": global_shap,
    }


def train_demand_forecasts(inv_path: Path, gold_out: Path) -> dict[str, Any]:
    """Benchmark SMA (Baseline) vs. LightGBM (ML) vs. PyTorch TFT (DL) on 14-day horizon."""
    inv = pd.read_parquet(inv_path)
    inv["event_date"] = pd.to_datetime(inv["event_date"])
    inv = inv.sort_values(["warehouse_id", "event_date"]).reset_index(drop=True)

    max_date = inv["event_date"].max()
    cutoff = max_date - pd.Timedelta(days=HORIZON)

    train_inv = inv[inv["event_date"] <= cutoff].copy()
    test_inv = inv[inv["event_date"] > cutoff].copy()

    # 1. Baseline: 7-day Simple Moving Average (SMA) per warehouse
    sma_last = (
        train_inv.groupby("warehouse_id", as_index=False)
        .tail(7)
        .groupby("warehouse_id", as_index=False)["daily_demand"]
        .mean()
        .rename(columns={"daily_demand": "p50_pred"})
    )
    sma_df = test_inv[["warehouse_id", "region", "event_date", "daily_demand"]].merge(
        sma_last, on="warehouse_id", how="left"
    )
    sma_df["model_name"] = "SMA_7D"
    sma_df["p10_pred"] = (sma_df["p50_pred"] * 0.88).round(1)
    sma_df["p50_pred"] = sma_df["p50_pred"].round(1)
    sma_df["p90_pred"] = (sma_df["p50_pred"] * 1.12).round(1)

    # 2. ML Forecaster: LightGBM with lag & calendar features (direct multi-step via lag>=14)
    feat_df = inv.copy()
    grp = feat_df.groupby("warehouse_id")["daily_demand"]
    feat_df["lag_14"] = grp.shift(14)
    feat_df["lag_21"] = grp.shift(21)
    feat_df["lag_28"] = grp.shift(28)
    feat_df["roll_mean_14"] = grp.transform(lambda s: s.shift(14).rolling(14).mean())
    feat_df["roll_std_14"] = grp.transform(lambda s: s.shift(14).rolling(14).std())
    feat_df["dow"] = feat_df["event_date"].dt.dayofweek
    feat_df["doy"] = feat_df["event_date"].dt.dayofyear
    feat_df["wh_cat"] = feat_df["warehouse_id"].astype("category")

    lgb_cols = ["wh_cat", "lag_14", "lag_21", "lag_28", "roll_mean_14", "roll_std_14", "dow", "doy"]
    lgb_train = feat_df[feat_df["event_date"] <= cutoff].dropna(subset=lgb_cols)
    lgb_test = feat_df[feat_df["event_date"] > cutoff].copy()

    lgb_reg = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_reg.fit(lgb_train[lgb_cols], lgb_train["daily_demand"])
    lgb_preds = np.maximum(10.0, lgb_reg.predict(lgb_test[lgb_cols]))

    lgb_df = lgb_test[["warehouse_id", "region", "event_date", "daily_demand"]].copy()
    lgb_df["model_name"] = "LightGBM"
    lgb_df["p50_pred"] = np.round(lgb_preds, 1)
    lgb_df["p10_pred"] = np.round(lgb_preds * 0.90, 1)
    lgb_df["p90_pred"] = np.round(lgb_preds * 1.10, 1)

    # 3. DL Forecaster: PyTorch Temporal Fusion Transformer (NeuralForecast, P10/P50/P90)
    nf_train = train_inv.rename(
        columns={"warehouse_id": "unique_id", "event_date": "ds", "daily_demand": "y"}
    )[["unique_id", "ds", "y"]]

    tft = TFT(
        h=HORIZON,
        input_size=42,
        hidden_size=32,
        n_head=2,
        max_steps=80,
        batch_size=32,
        learning_rate=1e-3,
        loss=MQLoss(level=[80]),
        random_seed=42,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    nf = NeuralForecast(models=[tft], freq="D")
    nf.fit(df=nf_train)
    tft_preds = nf.predict().reset_index()

    tft_preds = tft_preds.rename(
        columns={
            "unique_id": "warehouse_id",
            "ds": "event_date",
            "TFT-lo-80": "p10_pred",
            "TFT-median": "p50_pred",
            "TFT-hi-80": "p90_pred",
        }
    )
    tft_df = test_inv[["warehouse_id", "region", "event_date", "daily_demand"]].merge(
        tft_preds[["warehouse_id", "event_date", "p10_pred", "p50_pred", "p90_pred"]],
        on=["warehouse_id", "event_date"],
        how="left",
    )
    tft_df["model_name"] = "PyTorch_TFT"
    for col in ("p10_pred", "p50_pred", "p90_pred"):
        tft_df[col] = np.maximum(10.0, tft_df[col]).round(1)

    combined = pd.concat([sma_df, lgb_df, tft_df], ignore_index=True)
    combined = combined.rename(columns={"event_date": "forecast_date", "daily_demand": "actual_units"})
    combined["forecast_date"] = pd.to_datetime(combined["forecast_date"]).dt.strftime("%Y-%m-%d")
    combined = combined[
        ["warehouse_id", "region", "forecast_date", "model_name", "actual_units", "p10_pred", "p50_pred", "p90_pred"]
    ]

    n_rows = write_parquet(combined, gold_out)

    # Compute comparative accuracy metrics
    model_scores: dict[str, dict[str, float]] = {}
    for name, frame in (("SMA_7D", sma_df), ("LightGBM", lgb_df), ("PyTorch_TFT", tft_df)):
        y_true = frame["daily_demand"].to_numpy(dtype=np.float64)
        p50 = frame["p50_pred"].to_numpy(dtype=np.float64)
        p10 = frame["p10_pred"].to_numpy(dtype=np.float64)
        p90 = frame["p90_pred"].to_numpy(dtype=np.float64)
        cov = round(float(np.mean((y_true >= p10) & (y_true <= p90))) * 100.0, 2)
        model_scores[name] = {
            "wmape_pct": wmape(y_true, p50),
            "mae_units": round(float(mean_absolute_error(y_true, p50)), 2),
            "pinball_p50": pinball_loss(y_true, p50, 0.50),
            "coverage_80_pct": cov,
        }

    return {
        "horizon_days": HORIZON,
        "warehouses": 52,
        "forecast_rows": n_rows,
        "models": model_scores,
    }


def main() -> None:
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    silver_sample = data_dir / "silver" / "ml_shipments_sample.parquet"
    inv_path = data_dir / "bronze" / "inventory_snapshots" / "inventory_daily.parquet"
    gold_dir = data_dir / "gold"
    artifacts_dir = data_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("[Week 2 ML] Training LightGBM Delay Risk + SHAP + Isolation Forest...")
    ml_metrics = train_ml_delay_and_anomalies(
        sample_path=silver_sample,
        gold_out=gold_dir / "mart_delay_risk_shap.parquet",
    )
    print(
        f"  LightGBM ROC-AUC={ml_metrics['lgbm_roc_auc']} | F1={ml_metrics['lgbm_f1']} | "
        f"MAE={ml_metrics['lgbm_delay_mae_min']} min | Anomalies={ml_metrics['iso_anomalies_flagged']}"
    )

    print("[Week 2 DL] Training 14-day Demand Forecasters: SMA vs. LightGBM vs. PyTorch TFT...")
    dl_metrics = train_demand_forecasts(
        inv_path=inv_path,
        gold_out=gold_dir / "mart_demand_forecasts.parquet",
    )
    print("\n14-Day Warehouse Demand Forecast Benchmark (52 Warehouses):")
    print(f"{'Model':<14} {'WMAPE(%)':>10} {'MAE(units)':>12} {'Pinball50':>11} {'80% Cov(%)':>12}")
    for name, scores in dl_metrics["models"].items():
        print(
            f"{name:<14} {scores['wmape_pct']:>10.2f} {scores['mae_units']:>12.2f} "
            f"{scores['pinball_p50']:>11.3f} {scores['coverage_80_pct']:>12.2f}"
        )

    payload = {
        "run_utc": datetime.now(UTC).isoformat(),
        "ml_delay_risk": ml_metrics,
        "dl_demand_forecast": dl_metrics,
    }
    out_json = artifacts_dir / "model_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved ML + DL evaluation metrics -> {out_json}")


if __name__ == "__main__":
    main()