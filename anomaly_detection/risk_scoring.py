"""Risk scoring: scenario classification, alert generation and employee risk score.

This module turns a frame of scored logs into:
  * Per-row scenario tags
  * Priority classification (critical / high / medium / low)
  * Suggested analyst actions
  * Alert dicts suitable for :mod:`notifications`
  * Employee-level risk scores on a 0–100 scale
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from config_loader import load_config
from logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Scenario classification
# ---------------------------------------------------------------------------
_SCENARIO_ACTIONS: Dict[str, str] = {
    "after_hours_sensitive": "Review sensitive data access outside business hours",
    "large_exports": "Throttle/block large exports and inspect destination",
    "usb_exfil": "Disable USB storage and review file movements",
    "external_comms": "Scan outbound email for PII/PCI leakage",
    "privilege_mismatch": "Audit role assignments and escalated actions",
    "vpn_after_hours": "Verify VPN session legitimacy with user manager",
    "brute_force_login": "Lock account and enforce step-up auth",
    "lateral_movement": "Review endpoint logs for cross-system pivoting",
    "bulk_deletion": "Freeze account; check backup/restore required",
    "admin_abuse": "Open incident; require dual-approval for admin actions",
    "unusual_location": "Verify user location via out-of-band contact",
    "database_dump": "Block query; review DW extract history",
    "simultaneous_sessions": "Kill concurrent sessions; require re-auth",
    "weekend_access": "Verify weekend business justification",
}


def classify_scenarios_row(row: pd.Series) -> List[str]:
    """Return the list of scenarios triggered by a single event row."""
    scenarios: List[str] = []
    hour = int(row.get("access_time_hour", 12))
    action = str(row.get("action_type", ""))
    device = str(row.get("device_type", ""))
    role = str(row.get("role", ""))
    system = str(row.get("system", ""))
    records = int(row.get("records_count", 0) or 0)
    volume = float(row.get("data_volume_MB", 0.0) or 0.0)
    trust = float(row.get("device_trust_score", 1.0) or 1.0)
    pii = int(row.get("pii_involved", 0) or 0)
    pci = int(row.get("pci_involved", 0) or 0)
    usb = int(row.get("usb_connected", 0) or 0)
    weekend = bool(row.get("is_weekend", 0))
    after_hours = hour < 8 or hour > 18
    night = hour < 6 or hour >= 22
    sensitive = bool(pii or pci)

    if after_hours and sensitive:
        scenarios.append("after_hours_sensitive")
    if action in ("export_report", "download_file") and volume > 50:
        scenarios.append("large_exports")
    if usb and action in ("export_report", "download_file", "edit_resource"):
        scenarios.append("usb_exfil")
    if action in ("email_send", "email_receive"):
        scenarios.append("external_comms")
    if role in ("teller", "it_support", "analyst") and action in (
        "approve_txn", "privilege_escalation", "export_report"
    ):
        scenarios.append("privilege_mismatch")
    if device in ("vpn_session", "rdp") and after_hours and volume > 30:
        scenarios.append("vpn_after_hours")
    if action == "login":
        scenarios.append("brute_force_login")
    if action in ("edit_resource", "run_query") and after_hours and trust < 0.7:
        scenarios.append("lateral_movement")
    if action == "download_file" and volume > 200 and night:
        scenarios.append("bulk_deletion")
    if role == "security_admin" and action in ("export_report", "run_query") and after_hours:
        scenarios.append("admin_abuse")
    if device == "vpn_session" and night:
        scenarios.append("unusual_location")
    if system == "data_warehouse" and action in ("export_report", "run_query") and records > 100:
        scenarios.append("database_dump")
    if device in ("vpn_session", "rdp") and night:
        scenarios.append("simultaneous_sessions")
    if weekend and sensitive and action in ("export_report", "download_file"):
        scenarios.append("weekend_access")
    return scenarios


def classify_scenarios(df: pd.DataFrame) -> pd.Series:
    return df.apply(classify_scenarios_row, axis=1)


# ---------------------------------------------------------------------------
# Priority assignment
# ---------------------------------------------------------------------------
def assign_priority(score: float, scenarios: List[str]) -> str:
    cfg = load_config().risk_scoring.priority_thresholds
    s = float(score or 0.0)
    severe = {
        "admin_abuse", "bulk_deletion", "database_dump", "usb_exfil",
        "privilege_mismatch", "lateral_movement",
    }
    if s >= cfg.critical or (severe.intersection(scenarios) and s >= cfg.high):
        return "critical"
    if s >= cfg.high:
        return "high"
    if s >= cfg.medium:
        return "medium"
    if s >= cfg.low:
        return "low"
    return "low"


def recommend_action(scenarios: List[str]) -> str:
    if not scenarios:
        return "Monitor; no specific scenario triggered"
    return "; ".join(_SCENARIO_ACTIONS.get(s, s) for s in scenarios[:3])


# ---------------------------------------------------------------------------
# Alert generation
# ---------------------------------------------------------------------------
def generate_alerts(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Create an alerts frame from a scored-logs frame."""
    df = scored_df.copy()
    if "scenarios_list" not in df.columns:
        df["scenarios_list"] = classify_scenarios(df)
    df["priority"] = df.apply(
        lambda r: assign_priority(r.get("ensemble_score", r.get("anomaly_score", 0.0)),
                                  r["scenarios_list"]),
        axis=1,
    )
    df["recommended_action"] = df["scenarios_list"].apply(recommend_action)
    df["scenarios"] = df["scenarios_list"].apply(lambda xs: ",".join(xs))

    score_col = "ensemble_score" if "ensemble_score" in df.columns else "anomaly_score"
    alerts = df[df["priority"].isin(["critical", "high", "medium"])][
        ["employee_id", "timestamp", "priority", score_col,
         "action_type", "department", "scenarios", "recommended_action"]
    ].rename(columns={score_col: "score"})
    logger.info("Generated %d alerts", len(alerts))
    return alerts.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Employee risk score (0-100)
# ---------------------------------------------------------------------------
def compute_employee_risk(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the per-event scores into a per-employee 0-100 risk score."""
    cfg = load_config().risk_scoring.employee_score_weights
    df = scored_df.copy()
    if "scenarios_list" not in df.columns:
        df["scenarios_list"] = classify_scenarios(df)
    if "priority" not in df.columns:
        score_col = "ensemble_score" if "ensemble_score" in df.columns else "anomaly_score"
        df["priority"] = df.apply(lambda r: assign_priority(r[score_col], r["scenarios_list"]), axis=1)

    score_col = "ensemble_score" if "ensemble_score" in df.columns else "anomaly_score"
    df["severe"] = df["priority"].isin(["high", "critical"]).astype(int)

    group = df.groupby("employee_id")
    stats = group.agg(
        department=("department", lambda s: s.mode().iloc[0] if len(s) else ""),
        role=("role", lambda s: s.mode().iloc[0] if len(s) else ""),
        max_score=(score_col, "max"),
        mean_score=(score_col, "mean"),
        total_events=("employee_id", "count"),
        severe_events=("severe", "sum"),
        scenarios=("scenarios_list", lambda s: ",".join(sorted({x for xs in s for x in xs}))),
    ).reset_index()

    max_events = max(int(stats["total_events"].max()), 1)
    stats["event_count_norm"] = (stats["total_events"] / max_events).clip(0, 1)
    stats["severe_ratio"] = (stats["severe_events"] / stats["total_events"].replace(0, 1)).clip(0, 1)

    def _diversity(s: str) -> float:
        return min(len([x for x in s.split(",") if x]) / 6.0, 1.0)

    stats["diversity"] = stats["scenarios"].apply(_diversity)
    raw = (
        cfg.max_score * stats["max_score"].fillna(0.0)
        + cfg.mean_score * stats["mean_score"].fillna(0.0)
        + cfg.severe_count_ratio * stats["severe_ratio"]
        + cfg.event_count_norm * stats["event_count_norm"]
        + cfg.scenario_diversity * stats["diversity"]
    )
    stats["risk_score"] = (raw.clip(0, 1) * 100).round(2)
    return stats[[
        "employee_id", "department", "role", "risk_score",
        "total_events", "severe_events", "scenarios",
    ]].sort_values("risk_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# High-level orchestrator
# ---------------------------------------------------------------------------
def score_and_alert(scored_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (annotated logs, alerts, employee risk)."""
    df = scored_df.copy()
    df["scenarios_list"] = classify_scenarios(df)
    score_col = "ensemble_score" if "ensemble_score" in df.columns else "anomaly_score"
    df["priority"] = df.apply(
        lambda r: assign_priority(r[score_col], r["scenarios_list"]), axis=1
    )
    df["recommended_action"] = df["scenarios_list"].apply(recommend_action)
    df["scenarios"] = df["scenarios_list"].apply(lambda xs: ",".join(xs))

    alerts = generate_alerts(df)
    emp_risk = compute_employee_risk(df)
    return df.drop(columns=["scenarios_list"]), alerts, emp_risk
