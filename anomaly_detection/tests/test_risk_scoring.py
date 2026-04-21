"""Tests for :mod:`risk_scoring`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from risk_scoring import (
    assign_priority,
    classify_scenarios,
    compute_employee_risk,
    generate_alerts,
    score_and_alert,
)


def _build_frame() -> pd.DataFrame:
    rows = [
        dict(
            employee_id="E00001", role="security_admin", department="security",
            system="data_warehouse", action_type="export_report",
            file_type="csv", device_type="vpn_session", region="NA",
            timestamp="2024-06-01T23:30:00", access_time_hour=23,
            pii_involved=1, pci_involved=0, data_volume_MB=500.0,
            records_count=300, usb_connected=1, device_trust_score=0.3,
            transaction_amount=0.0, resource_id_hash="r1", ip_address="10.0.0.1",
            session_id="s1", is_anomalous=1, ensemble_score=0.95, anomaly_score=0.9,
            is_weekend=1,
        ),
        dict(
            employee_id="E00002", role="analyst", department="finance",
            system="core_banking", action_type="login",
            file_type="none", device_type="corporate_laptop", region="EU",
            timestamp="2024-06-01T10:00:00", access_time_hour=10,
            pii_involved=0, pci_involved=0, data_volume_MB=5.0,
            records_count=10, usb_connected=0, device_trust_score=0.9,
            transaction_amount=0.0, resource_id_hash="r2", ip_address="10.0.0.2",
            session_id="s2", is_anomalous=0, ensemble_score=0.1, anomaly_score=0.1,
            is_weekend=0,
        ),
    ]
    return pd.DataFrame(rows)


def test_classify_scenarios_detects_admin_abuse():
    df = _build_frame()
    scenarios = classify_scenarios(df)
    assert "admin_abuse" in scenarios.iloc[0]
    assert "database_dump" in scenarios.iloc[0]


def test_assign_priority_levels():
    assert assign_priority(0.95, []) == "critical"
    assert assign_priority(0.75, ["large_exports"]) == "high"
    assert assign_priority(0.6, []) == "medium"
    assert assign_priority(0.35, []) == "low"


def test_generate_alerts_filters_low_priority():
    df = _build_frame()
    df["scenarios_list"] = classify_scenarios(df)
    alerts = generate_alerts(df)
    assert len(alerts) >= 1
    assert (alerts["priority"].isin(["critical", "high", "medium"])).all()


def test_compute_employee_risk_scale():
    df = _build_frame()
    df["scenarios_list"] = classify_scenarios(df)
    df["priority"] = df.apply(
        lambda r: assign_priority(r["ensemble_score"], r["scenarios_list"]),
        axis=1,
    )
    risk = compute_employee_risk(df)
    assert risk["risk_score"].between(0, 100).all()
    assert "E00001" in risk["employee_id"].values


def test_score_and_alert_roundtrip():
    df = _build_frame()
    annotated, alerts, risk = score_and_alert(df)
    assert {"priority", "scenarios", "recommended_action"}.issubset(annotated.columns)
    assert len(risk) == df["employee_id"].nunique()
    assert (alerts.empty or set(alerts["priority"]) <= {"critical", "high", "medium"})
