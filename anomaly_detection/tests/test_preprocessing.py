"""Tests for the preprocessing and feature engineering layers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_generation import generate_dataset
from data_preprocessing import (
    add_temporal_features,
    fit_preprocessor,
    transform,
)
from feature_engineering import (
    INTERACTION_FEATURES,
    engineer_features,
    numeric_feature_columns,
)


def _small_df(seed: int = 1) -> pd.DataFrame:
    return generate_dataset(n_rows=400, anomaly_rate=0.1, output_path=None, seed=seed)


def test_add_temporal_features_adds_expected_cols():
    df = _small_df()
    out = add_temporal_features(df)
    for col in ["hour", "dayofweek", "is_weekend", "is_night",
                "hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
        assert col in out.columns


def test_fit_and_transform_have_matching_widths():
    df = _small_df()
    X, artifacts = fit_preprocessor(df)
    X_transformed = transform(df, artifacts)
    assert X.shape[1] == X_transformed.shape[1]
    assert X.dtype == np.float32


def test_transform_handles_unknown_categories():
    df = _small_df()
    _, artifacts = fit_preprocessor(df)
    df2 = df.copy()
    df2["region"] = "UNKNOWN_PLANET"
    X2 = transform(df2, artifacts)
    assert X2.shape[0] == len(df2)


def test_engineer_features_adds_interactions():
    df = _small_df()
    feat = engineer_features(df, window_days=7)
    for name in INTERACTION_FEATURES:
        assert name in feat.columns
    num_cols = numeric_feature_columns(feat)
    assert len(num_cols) > 20


def test_rolling_features_non_negative():
    df = _small_df()
    feat = engineer_features(df)
    assert (feat["rolling_events"] >= 0).all()
    assert (feat["rolling_volume"] >= 0).all()
