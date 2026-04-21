"""Email (SMTP) and Slack webhook notifications for high-priority alerts."""
from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Dict, Iterable, List, Optional

import requests

from config_loader import load_config
from logger import get_logger

logger = get_logger(__name__)


_PRIORITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def _passes_threshold(priority: str, trigger: str) -> bool:
    return _PRIORITY_RANK.get(priority.lower(), -1) >= _PRIORITY_RANK.get(trigger.lower(), 2)


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------
def send_email(subject: str, body: str, to: Optional[str] = None) -> bool:
    """Send a plain email using SMTP credentials from the environment."""
    cfg = load_config().notifications
    if not cfg.enabled:
        logger.debug("Notifications disabled; skipping email")
        return False

    host = os.environ.get("SMTP_HOST", cfg.smtp.host)
    port = int(os.environ.get("SMTP_PORT", cfg.smtp.port))
    user = os.environ.get("SMTP_USER", "")
    password = os.environ.get("SMTP_PASSWORD", "")
    sender = os.environ.get("SMTP_FROM", user)
    recipient = to or os.environ.get("SMTP_TO", "")

    if not (host and user and password and sender and recipient):
        logger.warning("SMTP not fully configured; skipping email")
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.attach(MIMEText(body, "html"))

    try:
        with smtplib.SMTP(host, port, timeout=15) as server:
            if cfg.smtp.use_tls:
                server.starttls()
            server.login(user, password)
            server.sendmail(sender, recipient.split(","), msg.as_string())
        logger.info("Email sent to %s (subject=%s)", recipient, subject)
        return True
    except Exception as exc:  # pragma: no cover - network
        logger.error("Email send failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Slack
# ---------------------------------------------------------------------------
def send_slack(message: str, webhook_url: Optional[str] = None) -> bool:
    """POST a message to a Slack incoming webhook."""
    cfg = load_config().notifications
    if not cfg.enabled:
        logger.debug("Notifications disabled; skipping Slack")
        return False
    webhook_url = webhook_url or os.environ.get(cfg.slack.webhook_env, "")
    if not webhook_url:
        logger.warning("SLACK webhook not configured; skipping Slack alert")
        return False
    try:
        resp = requests.post(webhook_url, json={"text": message}, timeout=10)
        resp.raise_for_status()
        logger.info("Slack notification sent")
        return True
    except Exception as exc:  # pragma: no cover - network
        logger.error("Slack send failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# High-level helper
# ---------------------------------------------------------------------------
def dispatch_alerts(alerts: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """Send email + Slack notifications for alerts above the configured trigger."""
    cfg = load_config().notifications
    sent = {"email": 0, "slack": 0, "skipped": 0}
    if not cfg.enabled:
        return sent

    trigger = cfg.priority_trigger
    filtered: List[Dict[str, Any]] = [
        a for a in alerts if _passes_threshold(a.get("priority", "low"), trigger)
    ]
    if not filtered:
        return sent

    summary_lines = [
        f"- [{a['priority'].upper()}] employee={a['employee_id']} "
        f"score={a.get('score', 0):.2f} scenarios={a.get('scenarios', '')}"
        for a in filtered[:25]
    ]
    summary = "\n".join(summary_lines)
    body_html = (
        f"<h3>Insider Threat Detection - {len(filtered)} new alerts</h3>"
        f"<pre>{summary}</pre>"
    )

    if send_email(f"[ITD] {len(filtered)} high-priority alerts", body_html):
        sent["email"] += 1
    if send_slack(f"*Insider Threat Detection*\n{summary}"):
        sent["slack"] += 1
    sent["skipped"] = len(list(alerts)) - len(filtered)
    return sent
