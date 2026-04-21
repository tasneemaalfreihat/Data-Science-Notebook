"""Advanced models: Extended IF, LightGBM, Transformer AE, GNN and LOF.

Each heavy dependency (``eif``, ``lightgbm``, ``tensorflow``, ``torch_geometric``)
is imported lazily. When a library is missing, a clearly-labeled fallback is used
so the pipeline remains runnable in minimal environments (e.g. unit tests).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from config_loader import load_config
from logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def _minmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return scores
    lo, hi = float(scores.min()), float(scores.max())
    if hi <= lo:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# 1. Extended Isolation Forest
# ---------------------------------------------------------------------------
def train_extended_isolation_forest(
    X: np.ndarray,
    contamination: float = 0.06,
    n_estimators: int = 300,
    extension_level: int = 1,
):
    """Train an Extended Isolation Forest.

    Falls back to the classic scikit-learn IsolationForest when the ``eif``
    package is unavailable (still satisfies the "isolation-forest family"
    contract required by the ensemble).
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    try:
        import eif
        n_features = X.shape[1]
        max_ext = max(0, n_features - 1)
        ext = min(extension_level, max_ext)
        model = eif.iForest(
            X, ntrees=n_estimators, sample_size=min(256, len(X)), ExtensionLevel=ext
        )
        model._kind = "eif"
        logger.info("Trained Extended IsolationForest (eif, ext=%d)", ext)
        return model
    except Exception as exc:  # pragma: no cover - exercised in minimal envs
        logger.warning("eif unavailable (%s); falling back to sklearn IsolationForest", exc)
        model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X)
        model._kind = "sklearn_iforest"  # type: ignore[attr-defined]
        return model


def extended_isolation_forest_scores(model: Any, X: np.ndarray) -> np.ndarray:
    kind = getattr(model, "_kind", "sklearn_iforest")
    X = np.ascontiguousarray(X, dtype=np.float64)
    if kind == "eif":
        raw = model.compute_paths(X_in=X)
        return _minmax(raw)
    raw = -model.score_samples(X)
    return _minmax(raw)


# ---------------------------------------------------------------------------
# 2. LightGBM
# ---------------------------------------------------------------------------
def train_lightgbm(X: np.ndarray, y: np.ndarray, params: Optional[Dict[str, Any]] = None):
    """Train a LightGBM binary classifier. Automatic class balancing."""
    try:
        import lightgbm as lgb
    except Exception as exc:  # pragma: no cover
        logger.warning("lightgbm unavailable (%s); falling back to GradientBoosting", exc)
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(random_state=42)
        model.fit(X, y)
        model._kind = "gbc"  # type: ignore[attr-defined]
        return model

    cfg = load_config().advanced_models.lightgbm
    pos = max(int((y == 1).sum()), 1)
    neg = max(int((y == 0).sum()), 1)
    scale_pos_weight = neg / pos

    default_params: Dict[str, Any] = dict(
        objective="binary",
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves,
        max_depth=cfg.max_depth,
        min_child_samples=cfg.min_child_samples,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        random_state=cfg.random_state,
        scale_pos_weight=scale_pos_weight,
        verbose=-1,
    )
    if params:
        default_params.update(params)

    model = lgb.LGBMClassifier(**default_params)
    model.fit(X, y)
    model._kind = "lightgbm"
    logger.info("Trained LightGBM (scale_pos_weight=%.3f)", scale_pos_weight)
    return model


def lightgbm_scores(model: Any, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(X)
    if proba.shape[1] == 2:
        return proba[:, 1]
    return proba.max(axis=1)


# ---------------------------------------------------------------------------
# 3. Transformer Autoencoder (Informer-style)
# ---------------------------------------------------------------------------
class _NumpySequenceAutoencoder:
    """Minimal fallback: uses per-feature mean/std reconstruction error."""

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, sequences: np.ndarray) -> None:
        flat = sequences.reshape(-1, sequences.shape[-1])
        self.mean_ = flat.mean(axis=0)
        self.std_ = flat.std(axis=0) + 1e-6

    def reconstruction_error(self, sequences: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        centered = (sequences - self.mean_) / self.std_
        return np.mean(centered ** 2, axis=(1, 2))


def _build_sequences(df: pd.DataFrame, feature_cols: List[str], seq_length: int) -> Tuple[np.ndarray, List[str]]:
    """Build per-employee sliding sequences. Short histories are zero-padded."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["employee_id", "timestamp"])

    sequences: List[np.ndarray] = []
    employee_ids: List[str] = []
    for emp, group in df.groupby("employee_id"):
        values = group[feature_cols].to_numpy(dtype=np.float32)
        if len(values) < seq_length:
            pad = np.zeros((seq_length - len(values), len(feature_cols)), dtype=np.float32)
            seq = np.vstack([pad, values])
            sequences.append(seq[-seq_length:])
            employee_ids.append(emp)
        else:
            for end in range(seq_length, len(values) + 1):
                sequences.append(values[end - seq_length:end])
                employee_ids.append(emp)
    return (
        np.stack(sequences) if sequences else np.zeros((0, seq_length, len(feature_cols)), dtype=np.float32),
        employee_ids,
    )


def _build_transformer_ae(seq_length: int, n_features: int, cfg):
    """Build a TensorFlow Transformer autoencoder. Returns a Keras Model."""
    import tensorflow as tf
    from tensorflow.keras import layers, Model

    def positional_encoding(length: int, depth: int) -> np.ndarray:
        depth = depth // 2
        positions = np.arange(length)[:, np.newaxis]
        depths = np.arange(depth)[np.newaxis, :] / depth
        angle_rates = 1 / (10000 ** depths)
        angle_rads = positions * angle_rates
        pe = np.concatenate([np.sin(angle_rads), np.cos(angle_rads)], axis=-1)
        return pe.astype(np.float32)

    inputs = layers.Input(shape=(seq_length, n_features))
    x = layers.Dense(cfg.d_model)(inputs)
    pe = tf.constant(positional_encoding(seq_length, cfg.d_model))
    x = x + pe

    for _ in range(cfg.num_layers):
        attn = layers.MultiHeadAttention(num_heads=cfg.num_heads, key_dim=cfg.d_model)(x, x)
        x = layers.LayerNormalization()(x + attn)
        ffn = layers.Dense(cfg.ff_dim, activation="relu")(x)
        ffn = layers.Dense(cfg.d_model)(ffn)
        x = layers.LayerNormalization()(x + ffn)
        x = layers.Dropout(cfg.dropout)(x)

    bottleneck = layers.GlobalAveragePooling1D()(x)
    decoded = layers.RepeatVector(seq_length)(bottleneck)
    for _ in range(cfg.num_layers):
        decoded = layers.Dense(cfg.d_model, activation="relu")(decoded)
    outputs = layers.Dense(n_features)(decoded)

    model = Model(inputs, outputs, name="transformer_autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg.learning_rate), loss="mse")
    return model


def train_transformer_autoencoder(
    df: pd.DataFrame,
    employee_id: Optional[str] = None,
    feature_cols: Optional[List[str]] = None,
    seq_length: Optional[int] = None,
    epochs: Optional[int] = None,
) -> Dict[str, Any]:
    """Train a Transformer autoencoder on per-employee sequences.

    Parameters
    ----------
    employee_id
        Kept for API compatibility; when provided, training is restricted to
        that employee's events (useful for per-employee fine-tuning).
    """
    cfg = load_config().advanced_models.transformer
    seq_length = seq_length or cfg.seq_length
    epochs = epochs or cfg.epochs

    if feature_cols is None:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        feature_cols = [c for c in num_cols if c not in ("is_anomalous",)]

    source_df = df[df["employee_id"] == employee_id] if employee_id else df
    sequences, _ = _build_sequences(source_df, feature_cols, seq_length)
    if len(sequences) == 0:
        logger.warning("No sequences built for transformer training")
        return {"model": None, "kind": "none", "feature_cols": feature_cols, "seq_length": seq_length}

    try:
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        model = _build_transformer_ae(seq_length, len(feature_cols), cfg)
        model.fit(
            sequences, sequences,
            epochs=epochs,
            batch_size=cfg.batch_size,
            verbose=0,
            shuffle=True,
        )
        logger.info("Trained Transformer AE on %d sequences for %d epochs", len(sequences), epochs)
        return {
            "model": model,
            "kind": "tf",
            "feature_cols": feature_cols,
            "seq_length": seq_length,
        }
    except Exception as exc:
        logger.warning("TensorFlow unavailable (%s); using numeric fallback AE", exc)
        fallback = _NumpySequenceAutoencoder()
        fallback.fit(sequences)
        return {
            "model": fallback,
            "kind": "numpy",
            "feature_cols": feature_cols,
            "seq_length": seq_length,
        }


def transformer_scores(artifact: Dict[str, Any], df: pd.DataFrame) -> pd.Series:
    """Return per-row anomaly scores; employees with shorter history share the same score."""
    if not artifact or artifact.get("model") is None:
        return pd.Series(np.zeros(len(df)), index=df.index)
    seq_length = artifact["seq_length"]
    feature_cols = artifact["feature_cols"]
    feature_cols = [c for c in feature_cols if c in df.columns]

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["employee_id", "timestamp"])

    per_employee: Dict[str, float] = {}
    for emp, group in df.groupby("employee_id"):
        values = group[feature_cols].to_numpy(dtype=np.float32)
        if len(values) < seq_length:
            pad = np.zeros((seq_length - len(values), len(feature_cols)), dtype=np.float32)
            seq = np.vstack([pad, values])[-seq_length:]
        else:
            seq = values[-seq_length:]
        batch = seq[np.newaxis, ...]
        if artifact["kind"] == "tf":
            recon = artifact["model"].predict(batch, verbose=0)
            err = float(np.mean((batch - recon) ** 2))
        else:
            err = float(artifact["model"].reconstruction_error(batch)[0])
        per_employee[emp] = err

    values = df["employee_id"].map(per_employee).fillna(0.0).to_numpy()
    if values.size:
        normalized = _minmax(values)
    else:
        normalized = values
    return pd.Series(normalized, index=df.index).reindex(range(len(df))).fillna(0.0)


# ---------------------------------------------------------------------------
# 4. Graph Neural Network
# ---------------------------------------------------------------------------
def build_employee_resource_graph(df: pd.DataFrame) -> Dict[str, Any]:
    """Return an employee→resource bipartite graph as arrays.

    The returned dict has:
      ``employees`` (List[str]), ``resources`` (List[str]),
      ``edges`` (ndarray shape [2, E]), and helpers to reindex.
    """
    employees = sorted(df["employee_id"].unique())
    resources = sorted(df["resource_id_hash"].unique())
    emp_idx = {e: i for i, e in enumerate(employees)}
    res_idx = {r: i + len(employees) for i, r in enumerate(resources)}

    edge_src = df["employee_id"].map(emp_idx).to_numpy(dtype=np.int64)
    edge_dst = df["resource_id_hash"].map(res_idx).to_numpy(dtype=np.int64)
    edges = np.vstack([
        np.concatenate([edge_src, edge_dst]),
        np.concatenate([edge_dst, edge_src]),
    ])

    num_nodes = len(employees) + len(resources)
    feat_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "is_anomalous"]
    emp_feats = df.groupby("employee_id")[feat_cols].mean().reindex(employees).fillna(0.0).to_numpy(np.float32)
    res_feats = df.groupby("resource_id_hash")[feat_cols].mean().reindex(resources).fillna(0.0).to_numpy(np.float32)
    node_features = np.vstack([emp_feats, res_feats])

    return {
        "employees": employees,
        "resources": resources,
        "emp_idx": emp_idx,
        "res_idx": res_idx,
        "edges": edges,
        "num_nodes": num_nodes,
        "node_features": node_features,
        "feat_cols": feat_cols,
    }


def _train_gcn(graph: Dict[str, Any], cfg) -> Optional[np.ndarray]:
    """Train a 3-layer GCN and return node embeddings (employees × out_channels)."""
    try:
        import torch
        from torch_geometric.data import Data
        from torch_geometric.nn import GCNConv
    except Exception as exc:  # pragma: no cover
        logger.warning("torch_geometric unavailable (%s); using feature-mean fallback", exc)
        return None

    x = torch.tensor(graph["node_features"], dtype=torch.float32)
    edge_index = torch.tensor(graph["edges"], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)

    class GCN(torch.nn.Module):
        def __init__(self, in_dim: int, hid: int, out_dim: int, num_layers: int, dropout: float) -> None:
            super().__init__()
            layers = []
            layers.append(GCNConv(in_dim, hid))
            for _ in range(max(num_layers - 2, 0)):
                layers.append(GCNConv(hid, hid))
            layers.append(GCNConv(hid, out_dim))
            self.layers = torch.nn.ModuleList(layers)
            self.dropout = dropout

        def forward(self, xf: torch.Tensor, ei: torch.Tensor) -> torch.Tensor:
            h = xf
            for i, conv in enumerate(self.layers):
                h = conv(h, ei)
                if i < len(self.layers) - 1:
                    h = torch.relu(h)
                    h = torch.nn.functional.dropout(h, p=self.dropout, training=self.training)
            return h

    model = GCN(
        in_dim=x.shape[1],
        hid=cfg.hidden_channels,
        out_dim=cfg.out_channels,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    model.train()
    for _ in range(cfg.epochs):
        optimizer.zero_grad()
        emb = model(data.x, data.edge_index)
        recon = emb @ emb.T
        target = torch.zeros_like(recon)
        ei = data.edge_index
        target[ei[0], ei[1]] = 1.0
        loss = torch.nn.functional.binary_cross_entropy_with_logits(recon, target)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        emb = model(data.x, data.edge_index).cpu().numpy()
    return emb[: len(graph["employees"])]


def compute_graph_anomaly_scores(df: pd.DataFrame) -> pd.Series:
    """Compute a graph-based anomaly score per row (broadcast from per-employee)."""
    cfg = load_config().advanced_models.gnn
    graph = build_employee_resource_graph(df)
    emp_embeddings = _train_gcn(graph, cfg)
    if emp_embeddings is None:
        emp_embeddings = graph["node_features"][: len(graph["employees"])]

    mean_emb = emp_embeddings.mean(axis=0, keepdims=True)
    distances = np.linalg.norm(emp_embeddings - mean_emb, axis=1)
    scores = _minmax(distances)
    per_emp = dict(zip(graph["employees"], scores))
    row_scores = df["employee_id"].map(per_emp).fillna(0.0).to_numpy()
    return pd.Series(row_scores, index=df.index)


# ---------------------------------------------------------------------------
# 5. Local Outlier Factor (peer-group)
# ---------------------------------------------------------------------------
def compute_lof_scores(
    df: pd.DataFrame,
    feature_cols: List[str],
    group_col: str = "department",
) -> pd.Series:
    """LOF per peer-group (default: department)."""
    cfg = load_config().advanced_models.lof
    feature_cols = [c for c in feature_cols if c in df.columns]
    out = np.zeros(len(df), dtype=np.float64)
    if not feature_cols:
        return pd.Series(out, index=df.index)

    for group_value, group in df.groupby(group_col):
        if len(group) < cfg.n_neighbors + 1:
            out[group.index.to_numpy()] = 0.0
            continue
        X = group[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
        lof = LocalOutlierFactor(
            n_neighbors=cfg.n_neighbors,
            contamination=min(max(cfg.contamination, 1e-4), 0.5),
            novelty=False,
        )
        try:
            lof.fit_predict(X)
            raw = -lof.negative_outlier_factor_
            out[group.index.to_numpy()] = raw
        except Exception as exc:
            logger.warning("LOF failed for group=%s: %s", group_value, exc)
    return pd.Series(_minmax(out), index=df.index)


# ---------------------------------------------------------------------------
# 6. Advanced Ensemble
# ---------------------------------------------------------------------------
@dataclass
class AdvancedEnsembleModel:
    """Ensemble of EIF, LightGBM, Transformer AE, LOF and GNN."""

    eif_model: Any = None
    lgb_model: Any = None
    transformer_artifact: Dict[str, Any] = field(default_factory=dict)
    feature_columns: List[str] = field(default_factory=list)
    weights: Dict[str, float] = field(default_factory=dict)

    # --- training -----------------------------------------------------------
    def train(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        y: Optional[np.ndarray] = None,
    ) -> "AdvancedEnsembleModel":
        cfg_adv = load_config().advanced_models
        self.feature_columns = list(feature_columns)

        X = df[self.feature_columns].fillna(0.0).to_numpy(dtype=np.float64)
        y = y if y is not None else df["is_anomalous"].to_numpy(dtype=int)

        self.eif_model = train_extended_isolation_forest(
            X,
            contamination=cfg_adv.extended_isolation_forest.contamination,
            n_estimators=cfg_adv.extended_isolation_forest.n_estimators,
            extension_level=cfg_adv.extended_isolation_forest.extension_level,
        )
        self.lgb_model = train_lightgbm(X, y)
        self.transformer_artifact = train_transformer_autoencoder(
            df, feature_cols=self.feature_columns
        )

        w = cfg_adv.ensemble_weights
        self.weights = {
            "eif": w.eif,
            "lightgbm": w.lightgbm,
            "transformer": w.transformer,
            "lof": w.lof,
            "graph": w.graph,
        }
        logger.info("AdvancedEnsembleModel trained with features=%d", len(self.feature_columns))
        return self

    # --- scoring ------------------------------------------------------------
    def predict_scores(
        self,
        df: pd.DataFrame,
        feature_columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        feature_columns = feature_columns or self.feature_columns
        feature_columns = [c for c in feature_columns if c in df.columns]

        X = df[feature_columns].fillna(0.0).to_numpy(dtype=np.float64)
        out = pd.DataFrame(index=df.index)
        out["eif_score"] = extended_isolation_forest_scores(self.eif_model, X) if self.eif_model is not None else 0.0
        out["lgb_score"] = lightgbm_scores(self.lgb_model, X) if self.lgb_model is not None else 0.0
        out["transformer_score"] = transformer_scores(self.transformer_artifact, df).to_numpy()
        out["lof_score"] = compute_lof_scores(df, feature_columns).to_numpy()
        out["graph_score"] = compute_graph_anomaly_scores(df).to_numpy()

        weights = self.weights or {"eif": 0.15, "lightgbm": 0.25, "transformer": 0.20, "lof": 0.20, "graph": 0.20}
        total = sum(weights.values()) or 1.0
        out["ensemble_score"] = (
            weights["eif"] * out["eif_score"]
            + weights["lightgbm"] * out["lgb_score"]
            + weights["transformer"] * out["transformer_score"]
            + weights["lof"] * out["lof_score"]
            + weights["graph"] * out["graph_score"]
        ) / total
        return out

    # --- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        transformer_save: Dict[str, Any] = {
            "kind": self.transformer_artifact.get("kind"),
            "feature_cols": self.transformer_artifact.get("feature_cols", []),
            "seq_length": self.transformer_artifact.get("seq_length"),
        }
        model_obj = self.transformer_artifact.get("model")
        if transformer_save["kind"] == "tf" and model_obj is not None:
            tf_path = path + ".transformer.keras"
            try:
                model_obj.save(tf_path)
                transformer_save["tf_path"] = tf_path
            except Exception as exc:
                logger.warning("Could not persist Keras model: %s", exc)
                transformer_save["kind"] = None
        elif transformer_save["kind"] == "numpy":
            transformer_save["numpy_model"] = model_obj

        payload = {
            "eif_model": self.eif_model,
            "lgb_model": self.lgb_model,
            "transformer": transformer_save,
            "feature_columns": self.feature_columns,
            "weights": self.weights,
        }
        joblib.dump(payload, path)
        logger.info("Saved AdvancedEnsembleModel to %s", path)

    @staticmethod
    def load(path: str) -> "AdvancedEnsembleModel":
        payload = joblib.load(path)
        obj = AdvancedEnsembleModel()
        obj.eif_model = payload.get("eif_model")
        obj.lgb_model = payload.get("lgb_model")
        obj.feature_columns = list(payload.get("feature_columns") or [])
        obj.weights = dict(payload.get("weights") or {})

        t = payload.get("transformer") or {}
        artifact: Dict[str, Any] = {
            "kind": t.get("kind"),
            "feature_cols": t.get("feature_cols", []),
            "seq_length": t.get("seq_length"),
            "model": None,
        }
        if t.get("kind") == "tf" and t.get("tf_path") and os.path.exists(t["tf_path"]):
            try:
                import tensorflow as tf
                artifact["model"] = tf.keras.models.load_model(t["tf_path"])
            except Exception as exc:
                logger.warning("Could not load TF model: %s", exc)
        elif t.get("kind") == "numpy":
            artifact["model"] = t.get("numpy_model")
        obj.transformer_artifact = artifact
        logger.info("Loaded AdvancedEnsembleModel from %s", path)
        return obj
