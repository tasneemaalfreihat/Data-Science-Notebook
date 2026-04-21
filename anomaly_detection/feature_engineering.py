"""Feature engineering: per-employee aggregations, rolling windows and
16 hand-crafted interaction features."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Per-employee aggregations
# ---------------------------------------------------------------------------
def employee_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame of aggregate statistics for each employee."""
    group = df.groupby("employee_id")
    agg = group.agg(
        emp_total_events=("employee_id", "count"),
        emp_unique_actions=("action_type", "nunique"),
        emp_unique_systems=("system", "nunique"),
        emp_unique_devices=("device_type", "nunique"),
        emp_unique_regions=("region", "nunique"),
        emp_mean_volume=("data_volume_MB", "mean"),
        emp_max_volume=("data_volume_MB", "max"),
        emp_mean_records=("records_count", "mean"),
        emp_max_records=("records_count", "max"),
        emp_usb_rate=("usb_connected", "mean"),
        emp_pii_rate=("pii_involved", "mean"),
        emp_pci_rate=("pci_involved", "mean"),
        emp_after_hours_rate=("access_time_hour",
                              lambda s: float(((s < 8) | (s > 18)).mean())),
        emp_mean_trust=("device_trust_score", "mean"),
        emp_min_trust=("device_trust_score", "min"),
    ).reset_index()
    return agg


def attach_employee_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """Merge per-employee aggregates back onto the event-level frame."""
    agg = employee_aggregations(df)
    return df.merge(agg, on="employee_id", how="left")


# ---------------------------------------------------------------------------
# Rolling windows
# ---------------------------------------------------------------------------
def rolling_features(df: pd.DataFrame, window_days: int = 7) -> pd.DataFrame:
    """Add per-employee rolling-window counts and volumes."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["employee_id", "timestamp"]).reset_index(drop=True)

    roll_window = f"{window_days}D"
    df["_one"] = 1.0

    def _roll(group: pd.DataFrame) -> pd.DataFrame:
        group = group.set_index("timestamp")
        out = pd.DataFrame(index=group.index)
        out["rolling_events"] = group["_one"].rolling(roll_window).sum()
        out["rolling_volume"] = group["data_volume_MB"].rolling(roll_window).sum()
        out["rolling_mean_volume"] = group["data_volume_MB"].rolling(roll_window).mean()
        out["rolling_usb_events"] = group["usb_connected"].rolling(roll_window).sum()
        out["rolling_pii_events"] = group["pii_involved"].rolling(roll_window).sum()
        return out.reset_index(drop=True)

    parts = []
    for _, group in df.groupby("employee_id", sort=False):
        parts.append(_roll(group))
    rolled = pd.concat(parts, ignore_index=True)
    df = pd.concat([df.reset_index(drop=True), rolled], axis=1)
    df = df.drop(columns=["_one"], errors="ignore")
    fill_cols = ["rolling_events", "rolling_volume", "rolling_mean_volume",
                 "rolling_usb_events", "rolling_pii_events"]
    df[fill_cols] = df[fill_cols].fillna(0.0)
    return df


# ---------------------------------------------------------------------------
# Interaction features (exactly 16)
# ---------------------------------------------------------------------------
INTERACTION_FEATURES: List[str] = [
    "int_pii_after_hours",
    "int_pci_after_hours",
    "int_usb_sensitive",
    "int_usb_volume",
    "int_admin_after_hours",
    "int_priv_mismatch_export",
    "int_vpn_after_hours_vol",
    "int_weekend_sensitive",
    "int_night_export",
    "int_dw_large_records",
    "int_low_trust_after_hours",
    "int_records_per_event",
    "int_volume_x_records",
    "int_external_comms_pii",
    "int_bulk_delete_night",
    "int_rate_of_usb_to_events",
]


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 16 interaction features required by the spec."""
    df = df.copy()
    hour = df["access_time_hour"].astype(int)
    df["_after_hours"] = ((hour < 8) | (hour > 18)).astype(int)
    df["_night"] = ((hour < 6) | (hour >= 22)).astype(int)

    is_sensitive = ((df["pii_involved"] == 1) | (df["pci_involved"] == 1)).astype(int)
    is_export = df["action_type"].isin(["export_report", "download_file"]).astype(int)
    is_admin = (df["role"] == "security_admin").astype(int)
    is_teller_like = df["role"].isin(["teller", "it_support", "analyst"]).astype(int)
    is_external = df["action_type"].isin(["email_send", "email_receive"]).astype(int)
    is_dw = (df["system"] == "data_warehouse").astype(int)
    is_vpn = df["device_type"].isin(["vpn_session", "rdp"]).astype(int)

    df["int_pii_after_hours"] = df["pii_involved"] * df["_after_hours"]
    df["int_pci_after_hours"] = df["pci_involved"] * df["_after_hours"]
    df["int_usb_sensitive"] = df["usb_connected"] * is_sensitive
    df["int_usb_volume"] = df["usb_connected"] * df["data_volume_MB"]
    df["int_admin_after_hours"] = is_admin * df["_after_hours"]
    df["int_priv_mismatch_export"] = is_teller_like * is_export
    df["int_vpn_after_hours_vol"] = is_vpn * df["_after_hours"] * df["data_volume_MB"]

    if "is_weekend" in df.columns:
        df["int_weekend_sensitive"] = df["is_weekend"] * is_sensitive
    else:
        dow = pd.to_datetime(df["timestamp"]).dt.dayofweek if "timestamp" in df.columns else 0
        df["int_weekend_sensitive"] = (np.asarray(dow) >= 5).astype(int) * is_sensitive

    df["int_night_export"] = df["_night"] * is_export
    df["int_dw_large_records"] = is_dw * (df["records_count"] > 100).astype(int)
    df["int_low_trust_after_hours"] = (df["device_trust_score"] < 0.5).astype(int) * df["_after_hours"]
    df["int_records_per_event"] = df["records_count"] / (df.get("emp_total_events", 1).replace(0, 1))
    df["int_volume_x_records"] = df["data_volume_MB"] * df["records_count"]
    df["int_external_comms_pii"] = is_external * df["pii_involved"]
    df["int_bulk_delete_night"] = (
        (df["action_type"] == "download_file").astype(int)
        * (df["data_volume_MB"] > 200).astype(int)
        * df["_night"]
    )
    if "emp_usb_rate" in df.columns:
        df["int_rate_of_usb_to_events"] = df["emp_usb_rate"]
    else:
        df["int_rate_of_usb_to_events"] = df["usb_connected"].astype(float)

    df = df.drop(columns=["_after_hours", "_night"], errors="ignore")
    return df


def engineer_features(df: pd.DataFrame, window_days: int = 7) -> pd.DataFrame:
    """Orchestrate the full feature-engineering pipeline."""
    df = attach_employee_aggregations(df)
    df = rolling_features(df, window_days=window_days)
    df = add_interaction_features(df)
    logger.info("Engineered features for %d rows; total cols: %d", len(df), df.shape[1])
    return df


def numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    """List numeric feature columns produced by :func:`engineer_features`."""
    ignore = {
        "employee_id", "role", "department", "system", "action_type", "file_type",
        "device_type", "region", "timestamp", "resource_id_hash", "ip_address",
        "session_id", "is_anomalous", "scenario",
    }
    return [
        c for c in df.columns
        if c not in ignore and pd.api.types.is_numeric_dtype(df[c])
    ]
