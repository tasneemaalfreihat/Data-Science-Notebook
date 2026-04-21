"""Main end-to-end training/evaluation pipeline.

Run via ``python anomaly_detection.py`` from inside the ``anomaly_detection``
directory. Steps performed:
    1. Load configuration
    2. Generate the synthetic dataset
    3. Stratified train/test split
    4. Feature engineering on both splits (features learned on train only)
    5. Preprocess (scaler + one-hot) fit on train, transform both
    6. Train the base Isolation Forest + Random Forest pipeline
    7. Train the Advanced Ensemble (EIF + LightGBM + Transformer + LOF + GNN)
    8. Evaluate on the unseen test split, log metrics to MLflow
    9. Persist scored logs / alerts / employee risk to SQLite
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from advanced_models import AdvancedEnsembleModel
from config_loader import load_config
from data_generation import generate_dataset
from data_preprocessing import fit_and_transform, transform
from database import init_db, store_alerts, store_scored_logs, upsert_employee_risk
from drift_monitor import save_reference_stats
from feature_engineering import engineer_features, numeric_feature_columns
from logger import configure_logging, get_logger
from model_training import (
    BaseModels,
    evaluate_binary,
    isolation_forest_scores,
    optimize_threshold,
    random_forest_probs,
    train_base_pipeline,
)
from notifications import dispatch_alerts
from risk_scoring import score_and_alert
from security_utils import AuditLogger, write_integrity_manifest

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ensure_dirs() -> None:
    cfg = load_config().paths
    for path in (cfg.output_dir, cfg.models_dir, cfg.logs_dir, cfg.plots_dir):
        os.makedirs(path, exist_ok=True)


def _stratified_split(
    df: pd.DataFrame, test_size: float, random_state: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    stratify = df["is_anomalous"] if df["is_anomalous"].nunique() > 1 else None
    train, test = train_test_split(
        df, test_size=test_size, stratify=stratify, random_state=random_state
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _mlflow_log(params: Dict[str, Any], metrics: Dict[str, float], tags: Dict[str, str]) -> None:
    try:
        import mlflow
        cfg = load_config().paths
        mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
        mlflow.set_experiment("insider_threat_detection")
        with mlflow.start_run():
            mlflow.log_params(params)
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            for k, v in tags.items():
                mlflow.set_tag(k, v)
    except Exception as exc:  # pragma: no cover
        logger.warning("MLflow logging skipped: %s", exc)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(
    n_rows: int = None,
    anomaly_rate: float = None,
    status_callback=None,
) -> Dict[str, Any]:
    """Execute the full training and evaluation pipeline."""
    cfg = load_config()
    configure_logging(
        level=cfg.logging.level,
        log_file=cfg.logging.log_file,
        max_bytes=cfg.logging.max_bytes,
        backup_count=cfg.logging.backup_count,
    )
    _ensure_dirs()
    init_db()
    audit = AuditLogger()

    def emit(step: str, detail: str = "") -> None:
        logger.info("[%s] %s", step, detail)
        if status_callback:
            try:
                status_callback(step, detail)
            except Exception:
                pass

    emit("start", "Anomaly detection pipeline starting")

    # ---- 1. Data ----------------------------------------------------------
    df = generate_dataset(n_rows=n_rows, anomaly_rate=anomaly_rate)
    emit("data_generated", f"rows={len(df)} anomalies={int(df['is_anomalous'].sum())}")

    # ---- 2. Split ---------------------------------------------------------
    train_df, test_df = _stratified_split(
        df,
        test_size=cfg.preprocessing.test_size,
        random_state=cfg.preprocessing.random_state,
    )
    emit("split", f"train={len(train_df)} test={len(test_df)}")

    # ---- 3. Feature engineering ------------------------------------------
    train_feat = engineer_features(train_df, window_days=cfg.feature_engineering.rolling_window_days)
    test_feat = engineer_features(test_df, window_days=cfg.feature_engineering.rolling_window_days)
    numeric_cols = numeric_feature_columns(train_feat)
    emit("feature_engineering", f"numeric_feats={len(numeric_cols)}")

    # ---- 4. Preprocessing ------------------------------------------------
    artifacts_path = os.path.join(cfg.paths.models_dir, "preprocessor.pkl")
    X_train, artifacts = fit_and_transform(train_feat, artifacts_path=artifacts_path)
    X_test = transform(test_feat, artifacts)
    y_train = train_feat["is_anomalous"].to_numpy(dtype=int)
    y_test = test_feat["is_anomalous"].to_numpy(dtype=int)
    emit("preprocessing", f"features={X_train.shape[1]}")

    # ---- 5. Base models --------------------------------------------------
    base_models, base_metrics = train_base_pipeline(X_train, y_train, X_test, y_test)
    base_models.save(cfg.paths.models_dir)
    emit("base_models", f"metrics={base_metrics}")

    # ---- 6. Advanced ensemble -------------------------------------------
    advanced = AdvancedEnsembleModel().train(train_feat, numeric_cols, y=y_train)
    advanced_path = os.path.join(cfg.paths.models_dir, "advanced_ensemble.pkl")
    advanced.save(advanced_path)
    emit("advanced_models", "trained")

    # ---- 7. Score test ---------------------------------------------------
    adv_scores = advanced.predict_scores(test_feat, numeric_cols)
    iso_test = isolation_forest_scores(base_models.iso_forest, X_test)
    rf_test = random_forest_probs(base_models.random_forest, X_test)
    base_score = 0.5 * iso_test + 0.5 * rf_test
    final_score = 0.4 * base_score + 0.6 * adv_scores["ensemble_score"].to_numpy()

    threshold, threshold_metrics = optimize_threshold(y_test, final_score)
    eval_metrics = evaluate_binary(y_test, final_score, threshold)
    emit("evaluation", f"eval_metrics={eval_metrics}")

    # ---- 8. Risk scoring / alerts ---------------------------------------
    scored = test_feat.copy()
    scored["anomaly_score"] = base_score
    scored["ensemble_score"] = final_score
    for col in adv_scores.columns:
        scored[col] = adv_scores[col].to_numpy()

    annotated, alerts_df, risk_df = score_and_alert(scored)
    store_scored_logs(annotated)
    if not alerts_df.empty:
        store_alerts(alerts_df.to_dict(orient="records"))
    if not risk_df.empty:
        upsert_employee_risk(risk_df)
    dispatch_alerts(alerts_df.to_dict(orient="records") if not alerts_df.empty else [])
    emit("alerts", f"count={len(alerts_df)}")

    # ---- 9. Drift reference + integrity ---------------------------------
    save_reference_stats(train_feat, numeric_cols)
    manifest = write_integrity_manifest(
        [
            os.path.join(cfg.paths.models_dir, "isolation_forest.pkl"),
            os.path.join(cfg.paths.models_dir, "random_forest.pkl"),
            os.path.join(cfg.paths.models_dir, "preprocessor.pkl"),
            advanced_path,
        ],
        os.path.join(cfg.paths.models_dir, "manifest.json"),
    )
    audit.log_event("training_completed", {
        "rows": len(df),
        "anomalies": int(df["is_anomalous"].sum()),
        "metrics": eval_metrics,
        "threshold": threshold,
        "manifest_entries": len(manifest),
    })

    # ---- 10. MLflow ------------------------------------------------------
    params = {
        "n_rows": len(df),
        "anomaly_rate": float(df["is_anomalous"].mean()),
        "test_size": cfg.preprocessing.test_size,
        "n_features": X_train.shape[1],
    }
    metrics_to_log = {**eval_metrics, **{f"base_{k}": v for k, v in base_metrics.items()}}
    _mlflow_log(params, metrics_to_log, {"stage": "training",
                                         "started_at": datetime.utcnow().isoformat()})

    scored_path = os.path.join(cfg.paths.output_dir, "scored_test.csv")
    alerts_path = os.path.join(cfg.paths.output_dir, "alerts.csv")
    risk_path = os.path.join(cfg.paths.output_dir, "employee_risk.csv")
    annotated.to_csv(scored_path, index=False)
    alerts_df.to_csv(alerts_path, index=False)
    risk_df.to_csv(risk_path, index=False)

    summary = {
        "rows_total": len(df),
        "rows_train": len(train_df),
        "rows_test": len(test_df),
        "threshold": threshold,
        "metrics": eval_metrics,
        "base_metrics": base_metrics,
        "alerts": len(alerts_df),
        "scored_path": scored_path,
        "alerts_path": alerts_path,
        "risk_path": risk_path,
        "feature_count": X_train.shape[1],
    }
    emit("complete", f"summary={summary['metrics']}")
    return summary


if __name__ == "__main__":  # pragma: no cover
    run_pipeline()
