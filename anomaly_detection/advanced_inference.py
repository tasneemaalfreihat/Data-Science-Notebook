"""Inference using the Advanced Ensemble (EIF + LightGBM + Transformer + LOF + GNN)."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from advanced_models import AdvancedEnsembleModel
from config_loader import load_config
from data_preprocessing import PreprocessorArtifacts, transform
from database import store_alerts, store_scored_logs, upsert_employee_risk
from feature_engineering import engineer_features, numeric_feature_columns
from logger import get_logger
from model_training import BaseModels, isolation_forest_scores, random_forest_probs
from risk_scoring import score_and_alert

logger = get_logger(__name__)


def _load_advanced(models_dir: str) -> AdvancedEnsembleModel:
    path = os.path.join(models_dir, "advanced_ensemble.pkl")
    if not os.path.exists(path):
        raise RuntimeError(
            f"No advanced ensemble model at {path}. Train via anomaly_detection.py first."
        )
    return AdvancedEnsembleModel.load(path)


def run_advanced_inference(
    df: Optional[pd.DataFrame] = None,
    persist: bool = True,
    blend_with_base: bool = True,
) -> Dict[str, Any]:
    """Score ``df`` with the advanced ensemble, optionally blending with base models."""
    cfg = load_config()
    advanced = _load_advanced(cfg.paths.models_dir)

    if df is None:
        from data_generation import generate_dataset
        df = generate_dataset(output_path=None)

    feat = engineer_features(df, window_days=cfg.feature_engineering.rolling_window_days)
    numeric_cols = advanced.feature_columns or numeric_feature_columns(feat)
    scores = advanced.predict_scores(feat, numeric_cols)

    if blend_with_base:
        try:
            base = BaseModels.load(cfg.paths.models_dir)
            artifacts = PreprocessorArtifacts.load(os.path.join(cfg.paths.models_dir, "preprocessor.pkl"))
            X = transform(feat, artifacts)
            iso_scores = isolation_forest_scores(base.iso_forest, X)
            rf_probs = random_forest_probs(base.random_forest, X)
            base_score = 0.5 * iso_scores + 0.5 * rf_probs
            feat["anomaly_score"] = base_score
            final = 0.4 * base_score + 0.6 * scores["ensemble_score"].to_numpy()
        except Exception as exc:
            logger.warning("Could not blend with base models: %s", exc)
            final = scores["ensemble_score"].to_numpy()
            feat["anomaly_score"] = final
    else:
        final = scores["ensemble_score"].to_numpy()
        feat["anomaly_score"] = final

    for col in scores.columns:
        feat[col] = scores[col].to_numpy()
    feat["ensemble_score"] = final

    annotated, alerts, risk = score_and_alert(feat)
    if persist:
        store_scored_logs(annotated)
        if not alerts.empty:
            store_alerts(alerts.to_dict(orient="records"))
        if not risk.empty:
            upsert_employee_risk(risk)

    return {
        "rows_scored": len(feat),
        "alerts": len(alerts),
        "avg_ensemble": float(np.mean(final)) if final.size else 0.0,
        "per_model_mean": {col: float(scores[col].mean()) for col in scores.columns},
    }


if __name__ == "__main__":  # pragma: no cover
    print(run_advanced_inference())
