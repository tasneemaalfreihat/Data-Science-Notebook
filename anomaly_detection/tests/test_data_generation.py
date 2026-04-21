"""Tests for the synthetic log generator."""
from __future__ import annotations

import pandas as pd

from data_generation import SCENARIO_WEIGHTS, generate_dataset


EXPECTED_COLUMNS = {
    "employee_id", "role", "department", "system", "action_type", "file_type",
    "device_type", "region", "timestamp", "access_time_hour", "pii_involved",
    "pci_involved", "data_volume_MB", "records_count", "usb_connected",
    "device_trust_score", "transaction_amount", "resource_id_hash",
    "ip_address", "session_id", "is_anomalous",
}


def test_generate_dataset_basic_shape():
    df = generate_dataset(n_rows=500, anomaly_rate=0.1, output_path=None)
    assert len(df) == 500
    assert EXPECTED_COLUMNS.issubset(set(df.columns))
    assert df["is_anomalous"].isin([0, 1]).all()


def test_generate_dataset_anomaly_rate_respected():
    df = generate_dataset(n_rows=1000, anomaly_rate=0.2, output_path=None)
    n_anom = int(df["is_anomalous"].sum())
    assert abs(n_anom - 200) <= 2, f"expected ~200 anomalies, got {n_anom}"


def test_all_scenarios_present_with_large_anomaly_rate():
    df = generate_dataset(n_rows=5000, anomaly_rate=0.3, output_path=None, seed=7)
    scenarios = set(df[df["is_anomalous"] == 1]["scenario"].unique())
    expected = set(SCENARIO_WEIGHTS.keys())
    missing = expected - scenarios
    assert not missing, f"scenarios missing: {missing}"


def test_timestamp_is_datetime():
    df = generate_dataset(n_rows=200, anomaly_rate=0.05, output_path=None)
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])


def test_seed_reproducibility():
    df1 = generate_dataset(n_rows=200, anomaly_rate=0.05, output_path=None, seed=123)
    df2 = generate_dataset(n_rows=200, anomaly_rate=0.05, output_path=None, seed=123)
    pd.testing.assert_frame_equal(
        df1.drop(columns=["session_id", "resource_id_hash"]).reset_index(drop=True),
        df2.drop(columns=["session_id", "resource_id_hash"]).reset_index(drop=True),
    )
