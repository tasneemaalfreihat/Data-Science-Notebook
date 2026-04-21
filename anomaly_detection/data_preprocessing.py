"""Preprocessing pipeline: temporal features, scaling and one-hot encoding.

Runs in batches to limit memory when processing large synthetic datasets.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config_loader import load_config
from logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Temporal features
# ---------------------------------------------------------------------------
def add_temporal_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Add a fixed set of temporal features derived from the timestamp column."""
    df = df.copy()
    df[ts_col] = pd.to_datetime(df[ts_col])
    df["hour"] = df[ts_col].dt.hour
    df["dayofweek"] = df[ts_col].dt.dayofweek
    df["day"] = df[ts_col].dt.day
    df["month"] = df[ts_col].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_night"] = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)
    df["is_after_hours"] = ((df["hour"] < 8) | (df["hour"] > 18)).astype(int)
    df["is_business_hours"] = ((df["hour"] >= 9) & (df["hour"] <= 17)).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7.0)
    return df


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------
@dataclass
class PreprocessorArtifacts:
    scaler: StandardScaler
    encoder: OneHotEncoder
    numeric_features: List[str]
    categorical_features: List[str]
    feature_names: List[str]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self, path)
        logger.info("Saved preprocessor artifacts to %s", path)

    @staticmethod
    def load(path: str) -> "PreprocessorArtifacts":
        obj = joblib.load(path)
        logger.info("Loaded preprocessor artifacts from %s", path)
        return obj


def _fit_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # sklearn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _extra_numeric_columns() -> List[str]:
    return [
        "hour", "dayofweek", "day", "month",
        "is_weekend", "is_night", "is_after_hours", "is_business_hours",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "pii_involved", "pci_involved", "usb_connected",
    ]


def fit_preprocessor(df: pd.DataFrame) -> Tuple[np.ndarray, PreprocessorArtifacts]:
    """Fit scaler + encoder on the training set and transform it."""
    cfg = load_config().preprocessing
    df = add_temporal_features(df)

    numeric_features = list(cfg.numeric_features) + [
        c for c in _extra_numeric_columns() if c in df.columns
    ]
    categorical_features = list(cfg.categorical_features)

    numeric_features = [c for c in numeric_features if c in df.columns]
    categorical_features = [c for c in categorical_features if c in df.columns]

    scaler = StandardScaler()
    encoder = _fit_encoder()

    X_num = scaler.fit_transform(df[numeric_features].fillna(0.0).astype(float))
    X_cat = encoder.fit_transform(df[categorical_features].fillna("unknown").astype(str))
    X = np.hstack([X_num, X_cat]).astype(np.float32)

    cat_names = list(encoder.get_feature_names_out(categorical_features))
    feature_names = list(numeric_features) + cat_names

    artifacts = PreprocessorArtifacts(
        scaler=scaler,
        encoder=encoder,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        feature_names=feature_names,
    )
    logger.info("Fitted preprocessor: %d features (%d numeric + %d categorical)",
                len(feature_names), len(numeric_features), len(cat_names))
    return X, artifacts


def transform(df: pd.DataFrame, artifacts: PreprocessorArtifacts) -> np.ndarray:
    """Apply a fitted preprocessor to new data (supports batching)."""
    df = add_temporal_features(df)
    cfg = load_config().preprocessing
    batch_size = cfg.batch_size

    num_df = df.reindex(columns=artifacts.numeric_features, fill_value=0).fillna(0.0).astype(float)
    cat_df = df.reindex(columns=artifacts.categorical_features, fill_value="unknown").fillna("unknown").astype(str)

    out_blocks = []
    for start in range(0, len(df), batch_size):
        end = start + batch_size
        X_num = artifacts.scaler.transform(num_df.iloc[start:end])
        X_cat = artifacts.encoder.transform(cat_df.iloc[start:end])
        out_blocks.append(np.hstack([X_num, X_cat]).astype(np.float32))
    return np.vstack(out_blocks) if out_blocks else np.zeros((0, len(artifacts.feature_names)), dtype=np.float32)


def fit_and_transform(
    df: pd.DataFrame, artifacts_path: Optional[str] = None
) -> Tuple[np.ndarray, PreprocessorArtifacts]:
    X, artifacts = fit_preprocessor(df)
    if artifacts_path:
        artifacts.save(artifacts_path)
    return X, artifacts
