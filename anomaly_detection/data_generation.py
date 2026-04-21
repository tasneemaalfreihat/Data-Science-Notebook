"""Synthetic log generator with 14 embedded anomaly scenarios.

The generator produces a 20-column tabular log. A configurable fraction
(:code:`anomaly_rate`) of the rows are flagged anomalous, with the anomalies
distributed across 14 scenarios according to the weights in the task spec.
"""
from __future__ import annotations

import hashlib
import os
import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config_loader import load_config
from logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Constants / enumerations
# ---------------------------------------------------------------------------
ROLES = [
    "teller", "analyst", "it_support", "security_admin", "manager",
    "hr", "developer", "auditor", "executive", "sales_agent",
]
DEPARTMENTS = [
    "retail_banking", "investment", "compliance", "it_operations", "security",
    "hr", "finance", "risk", "operations", "customer_service",
]
SYSTEMS = [
    "core_banking", "data_warehouse", "crm", "email_gateway",
    "file_server", "trade_execution", "ticketing", "hr_portal",
]
ACTIONS = [
    "login", "logout", "run_query", "export_report", "download_file",
    "edit_resource", "approve_txn", "email_send", "email_receive",
    "privilege_escalation", "config_change",
]
FILE_TYPES = ["csv", "xlsx", "pdf", "sql", "json", "zip", "none"]
DEVICE_TYPES = ["corporate_laptop", "corporate_desktop", "vpn_session", "rdp", "mobile"]
REGIONS = ["NA", "EU", "APAC", "LATAM", "MEA"]


# Scenario → weight (share of the anomalous rows)
SCENARIO_WEIGHTS: Dict[str, float] = {
    "after_hours_sensitive": 0.15,
    "large_exports": 0.12,
    "usb_exfil": 0.10,
    "external_comms": 0.10,
    "privilege_mismatch": 0.08,
    "vpn_after_hours": 0.08,
    "brute_force_login": 0.08,
    "lateral_movement": 0.07,
    "bulk_deletion": 0.06,
    "admin_abuse": 0.06,
    "unusual_location": 0.05,
    "database_dump": 0.04,
    "simultaneous_sessions": 0.03,
    "weekend_access": 0.02,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@dataclass
class _RNG:
    seed: int

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)


def _sample(rng: np.random.Generator, choices: List[str], size: int) -> np.ndarray:
    return rng.choice(choices, size=size)


def _hash_resource(rng: np.random.Generator, prefix: str = "res") -> str:
    token = secrets.token_hex(4) + f"-{rng.integers(0, 10_000_000)}"
    return hashlib.sha1(f"{prefix}:{token}".encode()).hexdigest()[:16]


def _random_ip(rng: np.random.Generator) -> str:
    return ".".join(str(int(x)) for x in rng.integers(1, 255, size=4))


def _timestamp_grid(n: int, start: str, end: str, rng: np.random.Generator) -> pd.DatetimeIndex:
    start_ts = pd.Timestamp(start).value
    end_ts = pd.Timestamp(end).value
    raw = rng.integers(start_ts, end_ts, size=n)
    return pd.to_datetime(raw)


# ---------------------------------------------------------------------------
# Baseline (non-anomalous) row generation
# ---------------------------------------------------------------------------
def _generate_normal_rows(n: int, n_employees: int, start: str, end: str, rng: np.random.Generator) -> pd.DataFrame:
    employee_ids = np.array([f"E{eid:05d}" for eid in rng.integers(1, n_employees + 1, size=n)])
    timestamps = _timestamp_grid(n, start, end, rng)
    hours = timestamps.hour

    df = pd.DataFrame({
        "employee_id": employee_ids,
        "role": _sample(rng, ROLES, n),
        "department": _sample(rng, DEPARTMENTS, n),
        "system": _sample(rng, SYSTEMS, n),
        "action_type": _sample(rng, ACTIONS, n),
        "file_type": _sample(rng, FILE_TYPES, n),
        "device_type": _sample(rng, DEVICE_TYPES, n),
        "region": _sample(rng, REGIONS, n),
        "timestamp": timestamps,
        "access_time_hour": hours,
        "pii_involved": rng.choice([0, 1], size=n, p=[0.82, 0.18]),
        "pci_involved": rng.choice([0, 1], size=n, p=[0.88, 0.12]),
        "data_volume_MB": np.round(rng.gamma(shape=2.0, scale=4.0, size=n), 2),
        "records_count": rng.integers(1, 100, size=n),
        "usb_connected": rng.choice([0, 1], size=n, p=[0.93, 0.07]),
        "device_trust_score": np.round(rng.beta(8, 2, size=n), 3),
        "transaction_amount": np.round(rng.gamma(2.0, 1500.0, size=n), 2),
        "resource_id_hash": [_hash_resource(rng) for _ in range(n)],
        "ip_address": [_random_ip(rng) for _ in range(n)],
        "session_id": [secrets.token_hex(6) for _ in range(n)],
        "is_anomalous": np.zeros(n, dtype=int),
    })
    return df


# ---------------------------------------------------------------------------
# Scenario injection
# ---------------------------------------------------------------------------
def _scenario_allocations(n_anomalies: int) -> Dict[str, int]:
    """Distribute anomaly rows across scenarios using Largest Remainder rounding.

    Weights are normalized so the counts always sum to exactly ``n_anomalies``
    and every scenario with a non-zero weight receives at least one row when
    ``n_anomalies`` is large enough.
    """
    if n_anomalies <= 0:
        return {name: 0 for name in SCENARIO_WEIGHTS}

    total_weight = sum(SCENARIO_WEIGHTS.values()) or 1.0
    raw = {name: (w / total_weight) * n_anomalies for name, w in SCENARIO_WEIGHTS.items()}
    floors = {name: int(v) for name, v in raw.items()}
    remainders = sorted(
        ((name, raw[name] - floors[name]) for name in raw),
        key=lambda kv: kv[1],
        reverse=True,
    )
    assigned = sum(floors.values())
    deficit = n_anomalies - assigned
    counts = dict(floors)
    for name, _ in remainders:
        if deficit <= 0:
            break
        counts[name] += 1
        deficit -= 1
    return counts


def _apply_scenario(df: pd.DataFrame, idx: np.ndarray, scenario: str, rng: np.random.Generator) -> None:
    """Mutate rows at positions ``idx`` to match the given scenario."""
    if idx.size == 0:
        return
    df.loc[idx, "is_anomalous"] = 1
    df.loc[idx, "scenario"] = scenario

    def _set_hours(hours_arr):
        hours_arr = np.asarray(hours_arr, dtype=np.int32)
        if df["access_time_hour"].dtype != np.int32:
            df["access_time_hour"] = df["access_time_hour"].astype(np.int32)
        df.loc[idx, "access_time_hour"] = hours_arr
        df.loc[idx, "timestamp"] = [ts.replace(hour=int(h)) for ts, h in zip(df.loc[idx, "timestamp"], hours_arr)]

    if scenario == "after_hours_sensitive":
        _set_hours(rng.choice(list(range(0, 8)) + list(range(19, 24)), size=idx.size))
        df.loc[idx, "pii_involved"] = 1
        df.loc[idx, "pci_involved"] = rng.choice([0, 1], size=idx.size, p=[0.3, 0.7])

    elif scenario == "large_exports":
        df.loc[idx, "action_type"] = _sample(rng, ["export_report", "download_file"], idx.size)
        df.loc[idx, "data_volume_MB"] = np.round(rng.uniform(60, 900, size=idx.size), 2)

    elif scenario == "usb_exfil":
        df.loc[idx, "usb_connected"] = 1
        df.loc[idx, "action_type"] = _sample(rng, ["export_report", "download_file", "edit_resource"], idx.size)
        df.loc[idx, "data_volume_MB"] = np.round(rng.uniform(40, 500, size=idx.size), 2)

    elif scenario == "external_comms":
        df.loc[idx, "action_type"] = _sample(rng, ["email_send", "email_receive"], idx.size)
        df.loc[idx, "system"] = "email_gateway"
        df.loc[idx, "data_volume_MB"] = np.round(rng.uniform(1, 20, size=idx.size), 2)
        df.loc[idx, "pii_involved"] = rng.choice([0, 1], size=idx.size, p=[0.2, 0.8])

    elif scenario == "privilege_mismatch":
        df.loc[idx, "role"] = _sample(rng, ["teller", "it_support", "analyst"], idx.size)
        df.loc[idx, "action_type"] = _sample(
            rng, ["approve_txn", "privilege_escalation", "export_report"], idx.size
        )

    elif scenario == "vpn_after_hours":
        df.loc[idx, "device_type"] = _sample(rng, ["vpn_session", "rdp"], idx.size)
        _set_hours(rng.choice(list(range(0, 6)) + list(range(20, 24)), size=idx.size))
        df.loc[idx, "data_volume_MB"] = np.round(rng.uniform(35, 400, size=idx.size), 2)

    elif scenario == "brute_force_login":
        df.loc[idx, "action_type"] = "login"
        df.loc[idx, "device_trust_score"] = np.round(rng.uniform(0.1, 0.4, size=idx.size), 3)
        df.loc[idx, "records_count"] = rng.integers(20, 200, size=idx.size)

    elif scenario == "lateral_movement":
        df.loc[idx, "action_type"] = _sample(rng, ["edit_resource", "run_query"], idx.size)
        _set_hours(rng.choice(list(range(0, 6)) + list(range(20, 24)), size=idx.size))
        df.loc[idx, "device_trust_score"] = np.round(rng.uniform(0.1, 0.65, size=idx.size), 3)

    elif scenario == "bulk_deletion":
        df.loc[idx, "action_type"] = "download_file"
        df.loc[idx, "data_volume_MB"] = np.round(rng.uniform(210, 1200, size=idx.size), 2)
        _set_hours(rng.choice(list(range(22, 24)) + list(range(0, 6)), size=idx.size))

    elif scenario == "admin_abuse":
        df.loc[idx, "role"] = "security_admin"
        df.loc[idx, "action_type"] = _sample(rng, ["export_report", "run_query"], idx.size)
        _set_hours(rng.choice(list(range(0, 7)) + list(range(20, 24)), size=idx.size))

    elif scenario == "unusual_location":
        df.loc[idx, "device_type"] = "vpn_session"
        _set_hours(rng.choice(list(range(22, 24)) + list(range(0, 6)), size=idx.size))
        df.loc[idx, "region"] = _sample(rng, ["MEA", "LATAM", "APAC"], idx.size)

    elif scenario == "database_dump":
        df.loc[idx, "system"] = "data_warehouse"
        df.loc[idx, "action_type"] = _sample(rng, ["export_report", "run_query"], idx.size)
        df.loc[idx, "records_count"] = rng.integers(110, 20_000, size=idx.size)
        df.loc[idx, "data_volume_MB"] = np.round(rng.uniform(80, 1500, size=idx.size), 2)

    elif scenario == "simultaneous_sessions":
        df.loc[idx, "device_type"] = _sample(rng, ["vpn_session", "rdp"], idx.size)
        _set_hours(rng.choice(list(range(22, 24)) + list(range(0, 6)), size=idx.size))

    elif scenario == "weekend_access":
        df.loc[idx, "action_type"] = _sample(rng, ["export_report", "download_file"], idx.size)
        df.loc[idx, "pii_involved"] = 1
        ts_new = []
        for ts in df.loc[idx, "timestamp"]:
            days_ahead = (5 - ts.weekday()) % 7
            if days_ahead == 0 and ts.weekday() < 5:
                days_ahead = 1
            ts_new.append(ts + pd.Timedelta(days=int(days_ahead)))
        df.loc[idx, "timestamp"] = ts_new


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------
def generate_dataset(
    n_rows: Optional[int] = None,
    n_employees: Optional[int] = None,
    anomaly_rate: Optional[float] = None,
    seed: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """Generate the synthetic dataset. Persists a CSV when ``output_path`` is set."""
    cfg = load_config()
    n_rows = n_rows or cfg.data.n_rows
    n_employees = n_employees or cfg.data.n_employees
    anomaly_rate = anomaly_rate if anomaly_rate is not None else cfg.data.anomaly_rate
    seed = seed if seed is not None else cfg.data.seed
    start_date = start_date or cfg.data.start_date
    end_date = end_date or cfg.data.end_date
    output_path = output_path or cfg.data.output_csv

    logger.info("Generating dataset: n_rows=%d, n_employees=%d, anomaly_rate=%.3f",
                n_rows, n_employees, anomaly_rate)
    rng = np.random.default_rng(seed)
    df = _generate_normal_rows(n_rows, n_employees, start_date, end_date, rng)
    df["scenario"] = "normal"

    n_anomalies = int(round(n_rows * anomaly_rate))
    if n_anomalies > 0:
        shuffled = rng.permutation(n_rows)
        allocations = _scenario_allocations(n_anomalies)
        cursor = 0
        for scenario, count in allocations.items():
            if count == 0:
                continue
            idx = shuffled[cursor:cursor + count]
            cursor += count
            _apply_scenario(df, idx, scenario, rng)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["access_time_hour"] = df["timestamp"].dt.hour
    df = df.sort_values("timestamp").reset_index(drop=True)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Wrote synthetic dataset to %s (%d rows)", output_path, len(df))

    return df


if __name__ == "__main__":  # pragma: no cover
    df = generate_dataset()
    print(df["scenario"].value_counts())
