"""Feature drift monitoring using PSI and the Kolmogorov–Smirnov test."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from config_loader import load_config
from logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# PSI / KS
# ---------------------------------------------------------------------------
def population_stability_index(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Return the PSI between two samples. Lower is better (< 0.1 stable)."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if expected.size == 0 or actual.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.unique(np.quantile(expected, quantiles))
    if len(bins) <= 2:
        bins = np.linspace(expected.min(), expected.max() + 1e-9, n_bins + 1)
    eps = 1e-6
    e_counts, _ = np.histogram(expected, bins=bins)
    a_counts, _ = np.histogram(actual, bins=bins)
    e_perc = np.clip(e_counts / max(e_counts.sum(), 1), eps, None)
    a_perc = np.clip(a_counts / max(a_counts.sum(), 1), eps, None)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))


def ks_test(expected: np.ndarray, actual: np.ndarray) -> Dict[str, float]:
    """Return KS statistic and p-value between two samples."""
    if len(expected) < 2 or len(actual) < 2:
        return {"statistic": 0.0, "p_value": 1.0}
    try:
        result = stats.ks_2samp(expected, actual)
        return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}
    except Exception:  # pragma: no cover
        return {"statistic": 0.0, "p_value": 1.0}


# ---------------------------------------------------------------------------
# Reference stats
# ---------------------------------------------------------------------------
def save_reference_stats(df: pd.DataFrame, feature_cols: Iterable[str], path: Optional[str] = None) -> str:
    cfg = load_config().drift
    path = path or cfg.reference_stats_path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: Dict[str, Dict[str, float]] = {}
    for col in feature_cols:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        values = df[col].dropna().astype(float)
        if values.empty:
            continue
        payload[col] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
            "median": float(values.median()),
            "q25": float(values.quantile(0.25)),
            "q75": float(values.quantile(0.75)),
            "sample": values.sample(min(len(values), 2000), random_state=42).tolist(),
        }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    logger.info("Saved reference stats for %d features to %s", len(payload), path)
    return path


def load_reference_stats(path: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    cfg = load_config().drift
    path = path or cfg.reference_stats_path
    if not os.path.exists(path):
        logger.warning("Reference stats not found at %s", path)
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# High-level detector
# ---------------------------------------------------------------------------
@dataclass
class DriftReport:
    drift_detected: bool
    offenders: List[str]
    details: Dict[str, Dict[str, float]]


def detect_drift(
    new_df: pd.DataFrame,
    feature_cols: Iterable[str],
    reference_path: Optional[str] = None,
) -> DriftReport:
    cfg = load_config().drift
    reference = load_reference_stats(reference_path)
    details: Dict[str, Dict[str, float]] = {}
    offenders: List[str] = []

    for col in feature_cols:
        if col not in new_df.columns or col not in reference:
            continue
        ref_sample = np.asarray(reference[col].get("sample", []), dtype=np.float64)
        new_sample = new_df[col].dropna().astype(float).to_numpy()
        if ref_sample.size == 0 or new_sample.size == 0:
            continue
        psi = population_stability_index(ref_sample, new_sample)
        ks = ks_test(ref_sample, new_sample)
        details[col] = {
            "psi": psi,
            "ks_statistic": ks["statistic"],
            "ks_p_value": ks["p_value"],
        }
        if psi >= cfg.psi_threshold or ks["p_value"] < cfg.ks_p_value:
            offenders.append(col)

    drift_detected = bool(offenders)
    if drift_detected:
        logger.warning("Drift detected in %d features: %s", len(offenders), offenders[:10])
    return DriftReport(drift_detected=drift_detected, offenders=offenders, details=details)
