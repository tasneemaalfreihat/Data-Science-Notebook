"""Baseline models: Isolation Forest + Random Forest with threshold tuning."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config_loader import load_config
from logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------
def train_isolation_forest(X_train: np.ndarray, X_val: Optional[np.ndarray] = None) -> IsolationForest:
    cfg = load_config().models.isolation_forest
    model = IsolationForest(
        n_estimators=cfg.n_estimators,
        max_samples=cfg.max_samples,
        contamination=cfg.contamination,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )
    model.fit(X_train)
    logger.info("Trained IsolationForest on %d samples", len(X_train))
    return model


def isolation_forest_scores(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """Return anomaly scores normalized to [0, 1] (higher == more anomalous)."""
    raw = -model.score_samples(X)
    lo, hi = raw.min(), raw.max()
    return (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------
def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray
) -> RandomForestClassifier:
    cfg = load_config().models.random_forest
    model = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        class_weight=cfg.class_weight,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )
    model.fit(X_train, y_train)
    logger.info("Trained RandomForest on %d samples (pos=%d)",
                len(X_train), int(y_train.sum()))
    return model


def random_forest_probs(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.shape[1] == 2:
        return proba[:, 1]
    return proba.max(axis=1)


# ---------------------------------------------------------------------------
# Threshold optimization
# ---------------------------------------------------------------------------
def optimize_threshold(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Pick the probability threshold that maximizes F1."""
    if len(np.unique(y_true)) < 2:
        return 0.5, {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
    best_idx = int(np.argmax(f1s[:-1])) if len(thresholds) else 0
    best_threshold = float(thresholds[best_idx]) if len(thresholds) else 0.5
    metrics = {
        "threshold": best_threshold,
        "f1": float(f1s[best_idx]),
        "precision": float(precisions[best_idx]),
        "recall": float(recalls[best_idx]),
    }
    return best_threshold, metrics


def evaluate_binary(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = (scores >= threshold).astype(int)
    metrics = {
        "threshold": threshold,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
    }
    try:
        metrics["auc"] = float(roc_auc_score(y_true, scores))
    except ValueError:
        metrics["auc"] = 0.0
    try:
        metrics["avg_precision"] = float(average_precision_score(y_true, scores))
    except ValueError:
        metrics["avg_precision"] = 0.0
    return metrics


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
@dataclass
class BaseModels:
    iso_forest: IsolationForest
    random_forest: RandomForestClassifier
    threshold: float

    def save(self, models_dir: str) -> None:
        os.makedirs(models_dir, exist_ok=True)
        joblib.dump(self.iso_forest, os.path.join(models_dir, "isolation_forest.pkl"))
        joblib.dump(self.random_forest, os.path.join(models_dir, "random_forest.pkl"))
        joblib.dump({"threshold": self.threshold},
                    os.path.join(models_dir, "base_threshold.pkl"))
        logger.info("Saved base models to %s", models_dir)

    @staticmethod
    def load(models_dir: str) -> "BaseModels":
        iso = joblib.load(os.path.join(models_dir, "isolation_forest.pkl"))
        rf = joblib.load(os.path.join(models_dir, "random_forest.pkl"))
        thr_file = os.path.join(models_dir, "base_threshold.pkl")
        threshold = joblib.load(thr_file)["threshold"] if os.path.exists(thr_file) else 0.5
        logger.info("Loaded base models from %s (threshold=%.3f)", models_dir, threshold)
        return BaseModels(iso, rf, threshold)


def train_base_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[BaseModels, Dict[str, float]]:
    iso = train_isolation_forest(X_train)
    rf = train_random_forest(X_train, y_train)

    iso_val = isolation_forest_scores(iso, X_val)
    rf_val = random_forest_probs(rf, X_val)
    combined = 0.5 * iso_val + 0.5 * rf_val

    threshold, thr_metrics = optimize_threshold(y_val, combined)
    metrics = evaluate_binary(y_val, combined, threshold)
    metrics.update({f"best_{k}": v for k, v in thr_metrics.items()})
    logger.info("Base pipeline metrics: %s", metrics)
    return BaseModels(iso, rf, threshold), metrics
