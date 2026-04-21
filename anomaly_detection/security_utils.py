"""Security helpers: audit logging, model integrity and input validation."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# SHA-256 model integrity
# ---------------------------------------------------------------------------
def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 checksum of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def write_integrity_manifest(paths: Iterable[str], manifest_path: str) -> Dict[str, str]:
    """Write a JSON manifest containing the SHA-256 of each input file."""
    manifest: Dict[str, str] = {}
    for p in paths:
        if os.path.exists(p):
            manifest[os.path.basename(p)] = sha256_file(p)
    Path(os.path.dirname(manifest_path) or ".").mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    logger.info("Wrote integrity manifest %s (%d entries)", manifest_path, len(manifest))
    return manifest


def verify_integrity_manifest(manifest_path: str, base_dir: Optional[str] = None) -> bool:
    """Verify the files listed in the manifest still match their recorded hash."""
    if not os.path.exists(manifest_path):
        logger.warning("No manifest found at %s", manifest_path)
        return False
    base_dir = base_dir or os.path.dirname(manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest: Dict[str, str] = json.load(fh)
    ok = True
    for fname, expected in manifest.items():
        full_path = os.path.join(base_dir, fname)
        if not os.path.exists(full_path):
            logger.error("Missing file listed in manifest: %s", full_path)
            ok = False
            continue
        actual = sha256_file(full_path)
        if actual != expected:
            logger.error("Integrity mismatch for %s: expected %s, got %s", fname, expected, actual)
            ok = False
    if ok:
        logger.info("Integrity manifest verified successfully: %s", manifest_path)
    return ok


# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------
class AuditLogger:
    """Append-only JSON-lines audit log for security-relevant events."""

    def __init__(self, path: str = "outputs/logs/audit.log") -> None:
        self.path = path
        Path(os.path.dirname(path) or ".").mkdir(parents=True, exist_ok=True)

    def log_event(self, event_type: str, payload: Dict[str, Any], actor: str = "system") -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "actor": actor,
            "event_type": event_type,
            "payload": payload,
        }
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
_SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_IP_REGEX = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d?\d)$"
)


def is_safe_identifier(value: str) -> bool:
    return bool(value) and bool(_SAFE_ID.match(value))


def is_valid_ip(value: str) -> bool:
    return bool(value) and bool(_IP_REGEX.match(value))


def sanitize_string(value: str, max_length: int = 128) -> str:
    """Strip control characters and clamp length; used for free-form inputs."""
    cleaned = "".join(ch for ch in str(value) if ch.isprintable())
    return cleaned[:max_length]


def validate_single_log(log: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an inbound single-log prediction payload.

    Returns a sanitized dict or raises :class:`ValueError`.
    """
    required = {
        "employee_id",
        "role",
        "department",
        "system",
        "action_type",
        "device_type",
        "region",
    }
    missing = required - set(log.keys())
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")

    safe: Dict[str, Any] = {}
    safe["employee_id"] = sanitize_string(log["employee_id"], 64)
    if not is_safe_identifier(safe["employee_id"]):
        raise ValueError("employee_id must match [A-Za-z0-9_-]{1,64}")

    for k in ["role", "department", "system", "action_type",
              "device_type", "region", "file_type"]:
        if k in log:
            safe[k] = sanitize_string(log.get(k, ""), 64)

    try:
        safe["data_volume_MB"] = float(log.get("data_volume_MB", 0.0))
        safe["records_count"] = int(log.get("records_count", 0))
        safe["transaction_amount"] = float(log.get("transaction_amount", 0.0))
        safe["access_time_hour"] = int(log.get("access_time_hour", 12))
        safe["device_trust_score"] = float(log.get("device_trust_score", 1.0))
        safe["pii_involved"] = int(bool(log.get("pii_involved", 0)))
        safe["pci_involved"] = int(bool(log.get("pci_involved", 0)))
        safe["usb_connected"] = int(bool(log.get("usb_connected", 0)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric field: {exc}") from exc

    if not (0 <= safe["access_time_hour"] <= 23):
        raise ValueError("access_time_hour must be within [0, 23]")
    if not (0.0 <= safe["device_trust_score"] <= 1.0):
        raise ValueError("device_trust_score must be within [0.0, 1.0]")
    if safe["data_volume_MB"] < 0:
        raise ValueError("data_volume_MB must be non-negative")

    if "ip_address" in log and log["ip_address"]:
        if not is_valid_ip(str(log["ip_address"])):
            raise ValueError("ip_address is not a valid IPv4 address")
        safe["ip_address"] = log["ip_address"]

    return safe
