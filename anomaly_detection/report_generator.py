"""Generate a standalone HTML report summarising the latest pipeline run."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from config_loader import load_config
from database import alert_counts, fetch_alerts, fetch_employee_risk, init_db
from logger import get_logger

logger = get_logger(__name__)


_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="UTF-8" />
<title>Insider Threat Detection Report</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #0f172a; color: #e5edf9;
       margin: 0; padding: 24px; }}
h1, h2 {{ margin: 0 0 12px; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 12px; margin: 16px 0; }}
.kpi {{ background: #17223b; padding: 16px; border-radius: 12px; }}
.kpi h4 {{ margin: 0; color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
.kpi .v {{ font-size: 26px; font-weight: 600; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
th, td {{ padding: 6px 10px; border-bottom: 1px solid #1f2b47; text-align: left; }}
th {{ color: #94a3b8; text-transform: uppercase; font-size: 11px; }}
.pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px;
         font-size: 11px; font-weight: 600; }}
.pill.critical {{ background: rgba(239, 68, 68, 0.2); color: #ef4444; }}
.pill.high {{ background: rgba(251, 146, 60, 0.2); color: #fb923c; }}
.pill.medium {{ background: rgba(250, 204, 21, 0.2); color: #facc15; }}
.pill.low {{ background: rgba(52, 211, 153, 0.2); color: #34d399; }}
</style>
</head><body>
<h1>Insider Threat Detection Report</h1>
<div style="color:#94a3b8; margin-bottom:16px;">Generated {generated_at}</div>

<div class="kpi-grid">
  <div class="kpi"><h4>Total Records</h4><div class="v">{total_records}</div></div>
  <div class="kpi"><h4>Anomalies</h4><div class="v">{anomalies}</div></div>
  <div class="kpi"><h4>Critical</h4><div class="v">{critical}</div></div>
  <div class="kpi"><h4>High</h4><div class="v">{high}</div></div>
  <div class="kpi"><h4>Medium</h4><div class="v">{medium}</div></div>
</div>

<h2>Top Alerts</h2>
{alerts_table}

<h2>Top Employees by Risk</h2>
{risk_table}

<h2>Scenario Summary</h2>
{scenario_table}
</body></html>
"""


def _alerts_table(rows) -> str:
    if not rows:
        return "<div>No alerts recorded.</div>"
    thead = "<tr><th>Priority</th><th>Employee</th><th>Timestamp</th><th>Action</th><th>Score</th><th>Scenarios</th></tr>"
    body = "".join(
        f"<tr><td><span class='pill {r['priority']}'>{r['priority']}</span></td>"
        f"<td>{r['employee_id']}</td><td>{r.get('timestamp','')}</td>"
        f"<td>{r.get('action_type','')}</td><td>{(r.get('score') or 0):.3f}</td>"
        f"<td>{r.get('scenarios','')}</td></tr>"
        for r in rows
    )
    return f"<table>{thead}{body}</table>"


def _risk_table(rows) -> str:
    if not rows:
        return "<div>No employee risk data.</div>"
    thead = "<tr><th>Employee</th><th>Department</th><th>Risk</th><th>Events</th><th>Severe</th></tr>"
    body = "".join(
        f"<tr><td>{r['employee_id']}</td><td>{r.get('department','')}</td>"
        f"<td>{r['risk_score']:.1f}</td><td>{r['total_events']}</td>"
        f"<td>{r['severe_events']}</td></tr>"
        for r in rows
    )
    return f"<table>{thead}{body}</table>"


def _scenario_table(alerts) -> str:
    counts: Dict[str, int] = {}
    for a in alerts:
        for tag in (a.get("scenarios", "") or "").split(","):
            tag = tag.strip()
            if tag:
                counts[tag] = counts.get(tag, 0) + 1
    if not counts:
        return "<div>No scenarios detected.</div>"
    rows = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    thead = "<tr><th>Scenario</th><th>Count</th></tr>"
    body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f"<table>{thead}{body}</table>"


def generate_report(output_path: Optional[str] = None) -> str:
    cfg = load_config()
    init_db()
    out_dir = Path(cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_path or str(out_dir / "report.html")

    scored_path = out_dir / "scored_test.csv"
    if scored_path.exists():
        df = pd.read_csv(scored_path)
        total = len(df)
        anomalies = int(df["is_anomalous"].sum()) if "is_anomalous" in df.columns else 0
    else:
        total, anomalies = 0, 0

    counts = alert_counts()
    alerts = fetch_alerts(limit=200)
    risk = fetch_employee_risk(limit=100)

    html = _REPORT_TEMPLATE.format(
        generated_at=datetime.utcnow().isoformat(),
        total_records=total,
        anomalies=anomalies,
        critical=counts.get("critical", 0),
        high=counts.get("high", 0),
        medium=counts.get("medium", 0),
        alerts_table=_alerts_table(alerts[:50]),
        risk_table=_risk_table(risk[:30]),
        scenario_table=_scenario_table(alerts),
    )
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    logger.info("Wrote HTML report to %s", output_path)
    return output_path


if __name__ == "__main__":  # pragma: no cover
    path = generate_report()
    print(f"Report written to {path}")
