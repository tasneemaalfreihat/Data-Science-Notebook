"""Tests for :mod:`advanced_models`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advanced_models import (
    AdvancedEnsembleModel,
    build_employee_resource_graph,
    compute_graph_anomaly_scores,
    compute_lof_scores,
    extended_isolation_forest_scores,
    lightgbm_scores,
    train_extended_isolation_forest,
    train_lightgbm,
    train_transformer_autoencoder,
    transformer_scores,
)
from data_generation import generate_dataset
from feature_engineering import engineer_features, numeric_feature_columns


@pytest.fixture(scope="module")
def feat_df() -> pd.DataFrame:
    df = generate_dataset(n_rows=400, anomaly_rate=0.15, output_path=None, seed=11)
    return engineer_features(df)


def test_extended_isolation_forest_scores_in_unit_interval(feat_df):
    cols = numeric_feature_columns(feat_df)
    X = feat_df[cols].fillna(0.0).to_numpy()
    model = train_extended_isolation_forest(X, n_estimators=50)
    scores = extended_isolation_forest_scores(model, X)
    assert scores.shape[0] == len(X)
    assert scores.min() >= 0.0
    assert scores.max() <= 1.0


def test_lightgbm_handles_imbalanced_data(feat_df):
    cols = numeric_feature_columns(feat_df)
    X = feat_df[cols].fillna(0.0).to_numpy()
    y = feat_df["is_anomalous"].to_numpy()
    model = train_lightgbm(X, y)
    scores = lightgbm_scores(model, X)
    assert scores.shape[0] == len(X)
    assert 0.0 <= scores.min() <= 1.0


def test_transformer_autoencoder_returns_scores_per_row(feat_df):
    cols = numeric_feature_columns(feat_df)[:8]
    artifact = train_transformer_autoencoder(
        feat_df, feature_cols=cols, seq_length=4, epochs=1
    )
    scores = transformer_scores(artifact, feat_df)
    assert len(scores) == len(feat_df)


def test_graph_anomaly_scores_shape(feat_df):
    scores = compute_graph_anomaly_scores(feat_df)
    assert len(scores) == len(feat_df)
    assert 0.0 <= float(scores.min()) <= 1.0
    assert 0.0 <= float(scores.max()) <= 1.0


def test_build_graph_shapes(feat_df):
    graph = build_employee_resource_graph(feat_df)
    n_emp = len(graph["employees"])
    n_res = len(graph["resources"])
    assert graph["num_nodes"] == n_emp + n_res
    assert graph["edges"].shape[0] == 2


def test_lof_scores_per_department(feat_df):
    cols = numeric_feature_columns(feat_df)
    scores = compute_lof_scores(feat_df, cols, group_col="department")
    assert len(scores) == len(feat_df)
    assert (scores >= 0).all()


def test_advanced_ensemble_train_and_predict(feat_df, tmp_path):
    cols = numeric_feature_columns(feat_df)
    ensemble = AdvancedEnsembleModel().train(feat_df, cols)
    out = ensemble.predict_scores(feat_df, cols)
    for col in ("eif_score", "lgb_score", "transformer_score", "lof_score",
                "graph_score", "ensemble_score"):
        assert col in out.columns
    path = str(tmp_path / "ensemble.pkl")
    ensemble.save(path)
    restored = AdvancedEnsembleModel.load(path)
    out2 = restored.predict_scores(feat_df, cols)
    assert out2.shape == out.shape
