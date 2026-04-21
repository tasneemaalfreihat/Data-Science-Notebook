"""Inference using the base pipeline (Isolation Forest + Random Forest)."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from config_loader import load_config
from data_preprocessing import PreprocessorArtifacts, transform
from database import store_alerts, store_scored_logs, upsert_employee_risk
from feature_engineering import engineer_features
from logger import get_logger
from model_training import (
    BaseModels,
    isolation_forest_scores,
    random_forest_probs,
)
from risk_scoring import score_and_alert

logger = get_logger(__name__)


def _require_models(models_dir: str) -> BaseModels:
    try:
        return BaseModels.load(models_dir)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"No trained base models found in {models_dir}. "
            "Run `python anomaly_detection.py` first."
        ) from exc


def _require_preprocessor(models_dir: str) -> PreprocessorArtifacts:
    path = os.path.join(models_dir, "preprocessor.pkl")
    if not os.path.exists(path):
        raise RuntimeError(f"No preprocessor artifact at {path}")
    return PreprocessorArtifacts.load(path)


def run_inference(
    df: Optional[pd.DataFrame] = None,
    persist: bool = True,
) -> Dict[str, Any]:
    """Run inference on ``df``. When ``df`` is None, a fresh synthetic dataset is generated."""
    cfg = load_config()
    models = _require_models(cfg.paths.models_dir)
    artifacts = _require_preprocessor(cfg.paths.models_dir)

    if df is None:
        from data_generation import generate_dataset
        df = generate_dataset(output_path=None)

    feat = engineer_features(df, window_days=cfg.feature_engineering.rolling_window_days)
    X = transform(feat, artifacts)
    iso_scores = isolation_forest_scores(models.iso_forest, X)
    rf_probs = random_forest_probs(models.random_forest, X)
    combined = 0.5 * iso_scores + 0.5 * rf_probs

    feat["anomaly_score"] = combined
    feat["ensemble_score"] = combined

    annotated, alerts, risk = score_and_alert(feat)
    logger.info("Base inference produced %d alerts on %d rows", len(alerts), len(feat))

    if persist:
        store_scored_logs(annotated)
        if not alerts.empty:
            store_alerts(alerts.to_dict(orient="records"))
        if not risk.empty:
            upsert_employee_risk(risk)

    return {
        "rows_scored": len(feat),
        "alerts": len(alerts),
        "threshold": models.threshold,
        "avg_score": float(np.mean(combined)) if combined.size else 0.0,
    }


if __name__ == "__main__":  # pragma: no cover
    print(run_inference())
