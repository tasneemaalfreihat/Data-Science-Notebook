"""FastAPI + integrated HTML dashboard for the anomaly detection system.

Run with::

    uvicorn app:app --reload --host 0.0.0.0 --port 8000

Endpoints:
    GET  /                   HTML Dashboard
    GET  /health             Health check
    POST /predict            Single log prediction
    POST /predict/batch      Batch prediction (max 1000)
    GET  /api/overview       KPIs + chart data
    GET  /api/alerts         Alerts list (optional ?priority=critical)
    GET  /api/risk           Employee risk list
    GET  /api/status         Models loaded / output files
    GET  /api/pipeline-status
    POST /api/train
    POST /api/inference
"""
from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from advanced_models import AdvancedEnsembleModel
from config_loader import load_config
from data_preprocessing import PreprocessorArtifacts, transform
from database import alert_counts, fetch_alerts, fetch_employee_risk, init_db
from feature_engineering import engineer_features, numeric_feature_columns
from logger import get_logger
from model_training import BaseModels, isolation_forest_scores, random_forest_probs
from risk_scoring import assign_priority, classify_scenarios_row, recommend_action
from security_utils import AuditLogger, validate_single_log

logger = get_logger(__name__)

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

app = FastAPI(title="Insider Threat Detection Dashboard", version="1.0.0")
cfg = load_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
security = HTTPBasic(auto_error=False)
_AUTH_USER = os.environ.get("DASHBOARD_USERNAME", "admin")
_AUTH_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "")


def auth_dependency(
    credentials: Optional[HTTPBasicCredentials] = Depends(security),
) -> str:
    """HTTPBasic auth using :func:`hmac.compare_digest`.

    When ``DASHBOARD_PASSWORD`` is empty (e.g. local dev), auth is skipped.
    """
    if not _AUTH_PASSWORD:
        return (credentials.username if credentials else "anonymous")
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )
    correct_user = hmac.compare_digest(credentials.username.encode(), _AUTH_USER.encode())
    correct_pass = hmac.compare_digest(credentials.password.encode(), _AUTH_PASSWORD.encode())
    if not (correct_user and correct_pass):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


# ---------------------------------------------------------------------------
# In-memory state / background pipeline runner
# ---------------------------------------------------------------------------
class PipelineState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = "idle"        # idle | running | complete | error
        self.action = ""             # training | inference
        self.last_update = datetime.utcnow().isoformat()
        self.logs: Deque[str] = deque(maxlen=300)
        self.last_result: Dict[str, Any] = {}
        self.last_error: str = ""
        self.last_trained: Optional[str] = None

    def log(self, message: str) -> None:
        stamp = datetime.utcnow().strftime("%H:%M:%S")
        self.logs.append(f"[{stamp}] {message}")
        self.last_update = datetime.utcnow().isoformat()


pipeline_state = PipelineState()
audit = AuditLogger()


# ---------------------------------------------------------------------------
# Model holder (lazy-loaded singletons)
# ---------------------------------------------------------------------------
class ModelHolder:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.base: Optional[BaseModels] = None
        self.advanced: Optional[AdvancedEnsembleModel] = None
        self.preproc: Optional[PreprocessorArtifacts] = None

    def reload(self) -> None:
        cfg = load_config()
        with self.lock:
            try:
                self.base = BaseModels.load(cfg.paths.models_dir)
            except Exception as exc:
                logger.info("Base models not loaded: %s", exc)
                self.base = None
            try:
                self.advanced = AdvancedEnsembleModel.load(
                    os.path.join(cfg.paths.models_dir, "advanced_ensemble.pkl")
                )
            except Exception as exc:
                logger.info("Advanced model not loaded: %s", exc)
                self.advanced = None
            try:
                self.preproc = PreprocessorArtifacts.load(
                    os.path.join(cfg.paths.models_dir, "preprocessor.pkl")
                )
            except Exception as exc:
                logger.info("Preprocessor not loaded: %s", exc)
                self.preproc = None


models = ModelHolder()


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    models.reload()
    logger.info("Application startup complete")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class SingleLog(BaseModel):
    employee_id: str = Field(..., max_length=64)
    role: str
    department: str
    system: str
    action_type: str
    device_type: str
    region: str
    file_type: Optional[str] = "csv"
    data_volume_MB: float = 0.0
    records_count: int = 0
    transaction_amount: float = 0.0
    access_time_hour: int = 12
    device_trust_score: float = 1.0
    pii_involved: int = 0
    pci_involved: int = 0
    usb_connected: int = 0
    ip_address: Optional[str] = None
    timestamp: Optional[str] = None


class BatchLogs(BaseModel):
    logs: List[SingleLog]


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------
def _log_to_df(log: Dict[str, Any]) -> pd.DataFrame:
    log = dict(log)
    if not log.get("timestamp"):
        log["timestamp"] = datetime.utcnow().isoformat()
    log.setdefault("file_type", "csv")
    log.setdefault("resource_id_hash", secrets.token_hex(8))
    log.setdefault("session_id", secrets.token_hex(6))
    if not log.get("ip_address"):
        log["ip_address"] = "10.0.0.1"
    log.setdefault("is_anomalous", 0)
    return pd.DataFrame([log])


def _score_logs(df: pd.DataFrame) -> pd.DataFrame:
    feat = engineer_features(df, window_days=cfg.feature_engineering.rolling_window_days)
    scores = pd.DataFrame(index=feat.index)

    if models.base is not None and models.preproc is not None:
        X = transform(feat, models.preproc)
        iso = isolation_forest_scores(models.base.iso_forest, X)
        rf = random_forest_probs(models.base.random_forest, X)
        base_score = 0.5 * iso + 0.5 * rf
        scores["base_score"] = base_score
    else:
        scores["base_score"] = 0.0

    if models.advanced is not None:
        feature_cols = models.advanced.feature_columns or numeric_feature_columns(feat)
        feature_cols = [c for c in feature_cols if c in feat.columns]
        adv = models.advanced.predict_scores(feat, feature_cols)
        for c in adv.columns:
            scores[c] = adv[c].to_numpy()
    else:
        for c in ("eif_score", "lgb_score", "transformer_score", "lof_score", "graph_score"):
            scores[c] = 0.0
        scores["ensemble_score"] = scores["base_score"]

    if "ensemble_score" in scores:
        final = 0.4 * scores["base_score"] + 0.6 * scores["ensemble_score"]
    else:
        final = scores["base_score"]
    scores["final_score"] = final

    for col in scores.columns:
        feat[col] = scores[col].to_numpy()
    feat["scenarios_list"] = feat.apply(classify_scenarios_row, axis=1)
    feat["priority"] = feat.apply(
        lambda r: assign_priority(r["final_score"], r["scenarios_list"]), axis=1
    )
    feat["recommended_action"] = feat["scenarios_list"].apply(recommend_action)
    return feat


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "base_models_loaded": models.base is not None,
        "advanced_loaded": models.advanced is not None,
        "preproc_loaded": models.preproc is not None,
        "pipeline_status": pipeline_state.status,
    }


@app.post("/predict")
def predict(log: SingleLog, _: str = Depends(auth_dependency)) -> Dict[str, Any]:
    try:
        safe = validate_single_log(log.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    df = _log_to_df({**log.model_dump(), **safe})
    feat = _score_logs(df)
    row = feat.iloc[0]
    return {
        "employee_id": row["employee_id"],
        "final_score": float(row["final_score"]),
        "base_score": float(row.get("base_score", 0.0)),
        "ensemble_score": float(row.get("ensemble_score", 0.0)),
        "eif_score": float(row.get("eif_score", 0.0)),
        "lgb_score": float(row.get("lgb_score", 0.0)),
        "transformer_score": float(row.get("transformer_score", 0.0)),
        "lof_score": float(row.get("lof_score", 0.0)),
        "graph_score": float(row.get("graph_score", 0.0)),
        "priority": row["priority"],
        "scenarios": list(row["scenarios_list"]),
        "recommended_action": row["recommended_action"],
    }


@app.post("/predict/batch")
def predict_batch(batch: BatchLogs, _: str = Depends(auth_dependency)) -> Dict[str, Any]:
    max_batch = load_config().api.max_batch_size
    if len(batch.logs) == 0:
        raise HTTPException(status_code=400, detail="Empty batch")
    if len(batch.logs) > max_batch:
        raise HTTPException(status_code=400, detail=f"Batch exceeds limit of {max_batch}")

    rows = [_log_to_df({**log.model_dump(), **validate_single_log(log.model_dump())}) for log in batch.logs]
    df = pd.concat(rows, ignore_index=True)
    feat = _score_logs(df)
    predictions: List[Dict[str, Any]] = []
    for _, r in feat.iterrows():
        predictions.append({
            "employee_id": r["employee_id"],
            "final_score": float(r["final_score"]),
            "priority": r["priority"],
            "scenarios": list(r["scenarios_list"]),
        })
    return {"count": len(predictions), "predictions": predictions}


@app.get("/api/overview")
def api_overview(_: str = Depends(auth_dependency)) -> Dict[str, Any]:
    scored_path = os.path.join(cfg.paths.output_dir, "scored_test.csv")
    counts = alert_counts()
    if not os.path.exists(scored_path):
        return {
            "total_records": 0,
            "anomalies": 0,
            "auc": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "critical": counts.get("critical", 0),
            "high": counts.get("high", 0),
            "medium": counts.get("medium", 0),
            "score_histogram": {"normal": [], "anomaly": [], "bins": []},
            "department": {"labels": [], "values": []},
            "scenarios": {"labels": [], "values": []},
            "threshold": 0.5,
        }

    df = pd.read_csv(scored_path)
    score_col = "ensemble_score" if "ensemble_score" in df.columns else "anomaly_score"
    scores = df[score_col].fillna(0.0).to_numpy()
    y = df["is_anomalous"].to_numpy()

    bins = [i / 20 for i in range(21)]
    import numpy as np
    hist_norm, _ = np.histogram(scores[y == 0], bins=bins)
    hist_anom, _ = np.histogram(scores[y == 1], bins=bins)

    dept = df[df["is_anomalous"] == 1]["department"].value_counts()
    scen_counts: Dict[str, int] = {}
    if "scenarios" in df.columns:
        for s in df[df["is_anomalous"] == 1]["scenarios"].fillna(""):
            for tag in str(s).split(","):
                tag = tag.strip()
                if tag:
                    scen_counts[tag] = scen_counts.get(tag, 0) + 1
    top_scen = sorted(scen_counts.items(), key=lambda kv: kv[1], reverse=True)[:12]

    from model_training import evaluate_binary
    from model_training import optimize_threshold
    threshold, _ = optimize_threshold(y, scores)
    metrics = evaluate_binary(y, scores, threshold)
    return {
        "total_records": int(len(df)),
        "anomalies": int(y.sum()),
        "auc": metrics["auc"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "precision": metrics["precision"],
        "threshold": threshold,
        "critical": counts.get("critical", 0),
        "high": counts.get("high", 0),
        "medium": counts.get("medium", 0),
        "score_histogram": {
            "normal": hist_norm.tolist(),
            "anomaly": hist_anom.tolist(),
            "bins": bins,
        },
        "department": {"labels": dept.index.tolist(), "values": dept.values.tolist()},
        "scenarios": {
            "labels": [k for k, _ in top_scen],
            "values": [v for _, v in top_scen],
        },
    }


@app.get("/api/alerts")
def api_alerts(priority: str = Query("all"), limit: int = 500,
               _: str = Depends(auth_dependency)) -> Dict[str, Any]:
    rows = fetch_alerts(priority=priority, limit=limit)
    return {"count": len(rows), "alerts": rows}


@app.get("/api/risk")
def api_risk(limit: int = Query(100, ge=1, le=500),
             _: str = Depends(auth_dependency)) -> Dict[str, Any]:
    rows = fetch_employee_risk(limit=limit)
    return {"count": len(rows), "employees": rows}


@app.get("/api/status")
def api_status(_: str = Depends(auth_dependency)) -> Dict[str, Any]:
    out_dir = Path(cfg.paths.output_dir)
    files: List[Dict[str, Any]] = []
    if out_dir.exists():
        for entry in sorted(out_dir.rglob("*")):
            if entry.is_file():
                try:
                    files.append({
                        "path": str(entry.relative_to(out_dir.parent)),
                        "size": entry.stat().st_size,
                        "modified": datetime.fromtimestamp(entry.stat().st_mtime).isoformat(),
                    })
                except Exception:
                    pass
    return {
        "models_loaded": {
            "base": models.base is not None,
            "advanced": models.advanced is not None,
            "preprocessor": models.preproc is not None,
        },
        "threshold": models.base.threshold if models.base else None,
        "n_features": len(models.preproc.feature_names) if models.preproc else None,
        "last_training": pipeline_state.last_trained,
        "output_files": files[-80:],
    }


@app.get("/api/pipeline-status")
def api_pipeline_status(_: str = Depends(auth_dependency)) -> Dict[str, Any]:
    return {
        "status": pipeline_state.status,
        "action": pipeline_state.action,
        "updated_at": pipeline_state.last_update,
        "logs": list(pipeline_state.logs),
        "last_result": pipeline_state.last_result,
        "last_error": pipeline_state.last_error,
    }


# ---------------------------------------------------------------------------
# Background pipeline
# ---------------------------------------------------------------------------
def _run_training(n_rows: int, anomaly_rate: float) -> None:
    from anomaly_detection import run_pipeline
    try:
        pipeline_state.status = "running"
        pipeline_state.action = "training"
        pipeline_state.log(f"Training started: rows={n_rows}, rate={anomaly_rate}")

        def cb(step: str, detail: str) -> None:
            pipeline_state.log(f"{step}: {detail}")

        result = run_pipeline(n_rows=n_rows, anomaly_rate=anomaly_rate, status_callback=cb)
        pipeline_state.last_result = result
        pipeline_state.last_trained = datetime.utcnow().isoformat()
        pipeline_state.status = "complete"
        pipeline_state.log("Training complete")
        audit.log_event("training", {"result": result})
        models.reload()
    except Exception as exc:  # pragma: no cover
        pipeline_state.status = "error"
        pipeline_state.last_error = str(exc)
        pipeline_state.log(f"ERROR: {exc}")
        logger.exception("Training failed")


def _run_inference_job(n_rows: int) -> None:
    from advanced_inference import run_advanced_inference
    from data_generation import generate_dataset
    try:
        pipeline_state.status = "running"
        pipeline_state.action = "inference"
        pipeline_state.log(f"Inference started: rows={n_rows}")
        df = generate_dataset(n_rows=n_rows, output_path=None)
        result = run_advanced_inference(df=df)
        pipeline_state.last_result = result
        pipeline_state.status = "complete"
        pipeline_state.log(f"Inference complete: alerts={result.get('alerts', 0)}")
        audit.log_event("inference", {"result": result})
    except Exception as exc:  # pragma: no cover
        pipeline_state.status = "error"
        pipeline_state.last_error = str(exc)
        pipeline_state.log(f"ERROR: {exc}")
        logger.exception("Inference failed")


class TrainRequest(BaseModel):
    n_rows: int = 10_000
    anomaly_rate: float = 0.06


class InferenceRequest(BaseModel):
    n_rows: int = 2_000


@app.post("/api/train")
def api_train(req: TrainRequest, _: str = Depends(auth_dependency)) -> Dict[str, Any]:
    if pipeline_state.status == "running":
        raise HTTPException(status_code=409, detail="Pipeline already running")
    threading.Thread(target=_run_training, args=(req.n_rows, req.anomaly_rate), daemon=True).start()
    return {"status": "started", "action": "training"}


@app.post("/api/inference")
def api_inference(req: InferenceRequest, _: str = Depends(auth_dependency)) -> Dict[str, Any]:
    if pipeline_state.status == "running":
        raise HTTPException(status_code=409, detail="Pipeline already running")
    threading.Thread(target=_run_inference_job, args=(req.n_rows,), daemon=True).start()
    return {"status": "started", "action": "inference"}


# ---------------------------------------------------------------------------
# HTML Dashboard
# ---------------------------------------------------------------------------
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Insider Threat Detection Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {
    --bg: #0f172a; --bg-panel: #111c33; --bg-card: #17223b;
    --text: #e5edf9; --muted: #94a3b8; --border: #1f2b47;
    --accent: #22d3ee; --green: #34d399; --yellow: #facc15;
    --orange: #fb923c; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); }
  header { padding: 16px 24px; background: var(--bg-panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; }
  header h1 { font-size: 18px; margin: 0; letter-spacing: 0.3px; }
  header .status { font-size: 12px; color: var(--muted); }
  nav.tabs { display: flex; gap: 6px; padding: 12px 24px; background: var(--bg-panel);
    border-bottom: 1px solid var(--border); }
  nav.tabs button { background: transparent; color: var(--muted); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; }
  nav.tabs button.active { color: var(--text); border-color: var(--accent); background: rgba(34, 211, 238, 0.08); }
  main { padding: 24px; display: grid; gap: 20px; }
  .grid { display: grid; gap: 16px; }
  .grid-3 { grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); }
  .grid-2 { grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }
  .kpi { background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
  .kpi h4 { margin: 0 0 6px; font-size: 12px; color: var(--muted); text-transform: uppercase; }
  .kpi .value { font-size: 26px; font-weight: 600; }
  .card { background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card h3 { margin: 0 0 12px; font-size: 14px; letter-spacing: 0.3px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  table th, table td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  table th { color: var(--muted); font-weight: 500; text-transform: uppercase; font-size: 11px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .pill.critical { background: rgba(239, 68, 68, 0.2); color: var(--red); }
  .pill.high { background: rgba(251, 146, 60, 0.2); color: var(--orange); }
  .pill.medium { background: rgba(250, 204, 21, 0.2); color: var(--yellow); }
  .pill.low { background: rgba(52, 211, 153, 0.2); color: var(--green); }
  input, select, button.action { padding: 8px 10px; border: 1px solid var(--border);
    background: var(--bg); color: var(--text); border-radius: 8px; font-size: 13px; }
  button.action { cursor: pointer; background: var(--accent); color: #0b1220; font-weight: 600; border: none; }
  button.action:disabled { opacity: 0.5; cursor: not-allowed; }
  .log { background: #0b1220; padding: 12px; border-radius: 8px; max-height: 220px; overflow-y: auto;
    font-family: "SF Mono", Consolas, monospace; font-size: 12px; color: #cbd5e1; }
  .bar-row { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; font-size: 12px; }
  .bar-row .bar { height: 14px; border-radius: 6px; background: linear-gradient(90deg, #34d399, #facc15, #ef4444); }
  .bar-row .emp { flex: 0 0 120px; }
  .bar-row .val { flex: 0 0 50px; text-align: right; font-variant-numeric: tabular-nums; }
  .login { max-width: 380px; margin: 80px auto; background: var(--bg-card); padding: 24px;
    border-radius: 12px; border: 1px solid var(--border); }
  .login h2 { margin-top: 0; }
  .login input { width: 100%; margin-bottom: 10px; }
  .login button { width: 100%; }
  .hide { display: none; }
  .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: flex-end; }
  .row label { font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  .stat-line { display: flex; justify-content: space-between; padding: 6px 0;
    border-bottom: 1px dashed var(--border); font-size: 13px; }
  .big-score { font-size: 44px; font-weight: 700; }
</style>
</head>
<body>
<div id="login" class="login">
  <h2>Dashboard Login</h2>
  <input id="user" type="text" placeholder="Username" autocomplete="username" />
  <input id="pass" type="password" placeholder="Password" autocomplete="current-password" />
  <button class="action" onclick="doLogin()">Sign in</button>
  <div id="login-msg" style="color: var(--red); font-size: 12px; margin-top: 8px;"></div>
</div>

<div id="app" class="hide">
  <header>
    <h1>Insider Threat Detection</h1>
    <div class="status">
      <span id="pipeline-indicator">idle</span>
      &middot; last refresh: <span id="refreshed">—</span>
    </div>
  </header>
  <nav class="tabs">
    <button class="tab active" data-tab="overview">Overview</button>
    <button class="tab" data-tab="alerts">Alerts</button>
    <button class="tab" data-tab="employees">Employees</button>
    <button class="tab" data-tab="control">Control</button>
    <button class="tab" data-tab="predict">Predict</button>
  </nav>

  <main>
    <section id="tab-overview">
      <div class="grid grid-3">
        <div class="kpi"><h4>Total Records</h4><div class="value" id="kpi-total">—</div></div>
        <div class="kpi"><h4>Anomalies</h4><div class="value" id="kpi-anom">—</div></div>
        <div class="kpi"><h4>AUC</h4><div class="value" id="kpi-auc">—</div></div>
        <div class="kpi"><h4>Recall</h4><div class="value" id="kpi-recall">—</div></div>
        <div class="kpi"><h4>F1</h4><div class="value" id="kpi-f1">—</div></div>
        <div class="kpi"><h4>Critical</h4><div class="value" id="kpi-critical">—</div></div>
        <div class="kpi"><h4>High</h4><div class="value" id="kpi-high">—</div></div>
        <div class="kpi"><h4>Medium</h4><div class="value" id="kpi-medium">—</div></div>
      </div>
      <div class="grid grid-2" style="margin-top:16px;">
        <div class="card"><h3>Score Distribution</h3><div id="chart-score"></div></div>
        <div class="card"><h3>Anomalies by Department</h3><div id="chart-dept"></div></div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>Detected Scenarios (Top 12)</h3>
        <div id="chart-scenarios"></div>
      </div>
    </section>

    <section id="tab-alerts" class="hide">
      <div class="grid grid-3">
        <div class="kpi"><h4>Critical</h4><div class="value" id="alert-critical">0</div></div>
        <div class="kpi"><h4>High</h4><div class="value" id="alert-high">0</div></div>
        <div class="kpi"><h4>Medium</h4><div class="value" id="alert-medium">0</div></div>
      </div>
      <div class="card" style="margin-top:16px;">
        <div class="row" style="margin-bottom:12px;">
          <label>Filter priority
            <select id="alert-filter" onchange="loadAlerts()">
              <option value="all">All</option>
              <option value="critical">Critical</option>
              <option value="high">High</option>
              <option value="medium">Medium</option>
              <option value="low">Low</option>
            </select>
          </label>
        </div>
        <table>
          <thead><tr>
            <th>Priority</th><th>Employee</th><th>Timestamp</th><th>Action</th>
            <th>Score</th><th>Scenarios</th>
          </tr></thead>
          <tbody id="alerts-body"></tbody>
        </table>
      </div>
    </section>

    <section id="tab-employees" class="hide">
      <div class="card">
        <div class="row" style="margin-bottom:12px;">
          <label>Top N employees
            <input type="range" id="top-n" min="10" max="100" value="25" oninput="renderRisk()" />
            <span id="top-n-val">25</span>
          </label>
        </div>
        <div id="risk-bars"></div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>Employee Risk Table</h3>
        <table>
          <thead><tr>
            <th>Employee</th><th>Department</th><th>Risk</th><th>Events</th><th>Severe</th>
          </tr></thead>
          <tbody id="emp-body"></tbody>
        </table>
      </div>
    </section>

    <section id="tab-control" class="hide">
      <div class="grid grid-2">
        <div class="card">
          <h3>Training</h3>
          <div class="row">
            <label>n_rows <input type="number" id="train-rows" value="10000" min="1000" /></label>
            <label>anomaly_rate <input type="number" id="train-rate" value="0.06" step="0.01" min="0.01" max="0.5" /></label>
            <button class="action" id="btn-train" onclick="startTraining()">Train Models</button>
          </div>
        </div>
        <div class="card">
          <h3>Inference</h3>
          <div class="row">
            <label>n_rows <input type="number" id="inf-rows" value="2000" min="100" /></label>
            <button class="action" id="btn-inf" onclick="startInference()">Run Inference</button>
          </div>
        </div>
      </div>
      <div class="card" style="margin-top:16px;">
        <h3>Pipeline Log</h3>
        <div class="log" id="pipe-log">idle</div>
      </div>
      <div class="grid grid-2" style="margin-top:16px;">
        <div class="card"><h3>System Status</h3>
          <div id="status-box"></div>
        </div>
        <div class="card"><h3>Output Files</h3>
          <div id="files-box" style="font-size:12px; max-height:240px; overflow-y:auto;"></div>
        </div>
      </div>
    </section>

    <section id="tab-predict" class="hide">
      <div class="card">
        <h3>Predict Single Event</h3>
        <div class="row">
          <label>Employee ID <input id="p-emp" value="E00001"/></label>
          <label>Role <input id="p-role" value="analyst"/></label>
          <label>Department <input id="p-dept" value="finance"/></label>
          <label>System <input id="p-sys" value="data_warehouse"/></label>
          <label>Action <input id="p-act" value="export_report"/></label>
          <label>Device <input id="p-dev" value="corporate_laptop"/></label>
          <label>Region <input id="p-reg" value="NA"/></label>
        </div>
        <div class="row" style="margin-top:10px;">
          <label>Data Volume (MB) <input id="p-vol" type="number" value="120"/></label>
          <label>Records <input id="p-rec" type="number" value="500"/></label>
          <label>Access Hour <input id="p-hour" type="number" value="22"/></label>
          <label>Trust Score <input id="p-trust" type="number" step="0.01" value="0.5"/></label>
          <label>PII <input id="p-pii" type="number" min="0" max="1" value="1"/></label>
          <label>USB <input id="p-usb" type="number" min="0" max="1" value="1"/></label>
          <button class="action" onclick="runPredict()">Predict</button>
        </div>
      </div>
      <div class="card" style="margin-top:16px;">
        <div style="display:flex; gap:32px; align-items:center; flex-wrap:wrap;">
          <div>
            <h4 style="margin:0 0 6px;">Anomaly Score</h4>
            <div class="big-score" id="pred-score">—</div>
          </div>
          <div>
            <h4 style="margin:0 0 6px;">Priority</h4>
            <span id="pred-priority" class="pill low">—</span>
          </div>
          <div>
            <h4 style="margin:0 0 6px;">Scenarios</h4>
            <div id="pred-scenarios">—</div>
          </div>
        </div>
        <div class="stat-line" style="margin-top:16px;"><span>Recommended Action</span><span id="pred-action"></span></div>
      </div>
    </section>
  </main>
</div>

<script>
let AUTH = null;

function authHeaders() {
  const h = { "Content-Type": "application/json" };
  if (AUTH) h["Authorization"] = "Basic " + btoa(AUTH.user + ":" + AUTH.pass);
  return h;
}

async function api(path, opts = {}) {
  opts.headers = Object.assign({}, authHeaders(), opts.headers || {});
  const resp = await fetch(path, opts);
  if (resp.status === 401) { showLogin("Invalid credentials"); throw new Error("401"); }
  if (!resp.ok) throw new Error("HTTP " + resp.status);
  return resp.json();
}

function showLogin(msg) {
  document.getElementById("login").classList.remove("hide");
  document.getElementById("app").classList.add("hide");
  if (msg) document.getElementById("login-msg").innerText = msg;
}

function showApp() {
  document.getElementById("login").classList.add("hide");
  document.getElementById("app").classList.remove("hide");
  refreshAll();
  setInterval(refreshAll, 60000);
  setInterval(pollPipeline, 2000);
}

async function doLogin() {
  AUTH = { user: document.getElementById("user").value || "admin",
           pass: document.getElementById("pass").value };
  try {
    await api("/api/status");
    showApp();
  } catch (e) { /* stays on login */ }
}

document.querySelectorAll("nav.tabs button").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll("nav.tabs button").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    ["overview","alerts","employees","control","predict"].forEach(id => {
      document.getElementById("tab-" + id).classList.add("hide");
    });
    document.getElementById("tab-" + b.dataset.tab).classList.remove("hide");
  };
});

async function refreshAll() {
  document.getElementById("refreshed").innerText = new Date().toLocaleTimeString();
  await Promise.all([loadOverview(), loadAlerts(), loadRisk(), loadStatus()]);
}

async function loadOverview() {
  try {
    const d = await api("/api/overview");
    document.getElementById("kpi-total").innerText = d.total_records;
    document.getElementById("kpi-anom").innerText = d.anomalies;
    document.getElementById("kpi-auc").innerText = (d.auc || 0).toFixed(3);
    document.getElementById("kpi-recall").innerText = (d.recall || 0).toFixed(3);
    document.getElementById("kpi-f1").innerText = (d.f1 || 0).toFixed(3);
    document.getElementById("kpi-critical").innerText = d.critical || 0;
    document.getElementById("kpi-high").innerText = d.high || 0;
    document.getElementById("kpi-medium").innerText = d.medium || 0;

    const binsMid = (d.score_histogram.bins || []).slice(0, -1).map((b, i) => (b + d.score_histogram.bins[i+1]) / 2);
    Plotly.react("chart-score", [
      { x: binsMid, y: d.score_histogram.normal, type: "bar", name: "normal", marker: { color: "#34d399" } },
      { x: binsMid, y: d.score_histogram.anomaly, type: "bar", name: "anomaly", marker: { color: "#ef4444" } },
      { x: [d.threshold, d.threshold], y: [0, Math.max(...(d.score_histogram.normal || [1]))],
        mode: "lines", line: { color: "#22d3ee", dash: "dash" }, name: "threshold" }
    ], chartLayout("score", "score"));

    Plotly.react("chart-dept", [{ type: "bar", x: d.department.labels, y: d.department.values,
      marker: { color: "#22d3ee" } }], chartLayout("department"));
    Plotly.react("chart-scenarios", [{ type: "bar", x: d.scenarios.labels, y: d.scenarios.values,
      marker: { color: "#fb923c" } }], chartLayout("scenario"));
  } catch (e) { console.error(e); }
}

function chartLayout(xLabel = "") {
  return {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#e5edf9", size: 11 },
    margin: { l: 40, r: 16, t: 16, b: 40 },
    barmode: "overlay",
    xaxis: { title: xLabel, gridcolor: "#1f2b47" },
    yaxis: { gridcolor: "#1f2b47" },
    legend: { orientation: "h" }
  };
}

async function loadAlerts() {
  try {
    const p = document.getElementById("alert-filter").value;
    const d = await api("/api/alerts?priority=" + encodeURIComponent(p));
    const counts = { critical: 0, high: 0, medium: 0 };
    d.alerts.forEach(a => { if (counts[a.priority] !== undefined) counts[a.priority]++; });
    document.getElementById("alert-critical").innerText = counts.critical;
    document.getElementById("alert-high").innerText = counts.high;
    document.getElementById("alert-medium").innerText = counts.medium;
    const rows = d.alerts.slice(0, 200).map(a => `
      <tr>
        <td><span class="pill ${a.priority}">${a.priority}</span></td>
        <td>${a.employee_id}</td>
        <td>${a.timestamp || ""}</td>
        <td>${a.action_type || ""}</td>
        <td>${(a.score || 0).toFixed(3)}</td>
        <td>${a.scenarios || ""}</td>
      </tr>`).join("");
    document.getElementById("alerts-body").innerHTML = rows || '<tr><td colspan=6 style="color:var(--muted)">No alerts</td></tr>';
  } catch (e) { console.error(e); }
}

let RISK_CACHE = [];

async function loadRisk() {
  try {
    const d = await api("/api/risk?limit=200");
    RISK_CACHE = d.employees;
    renderRisk();
    const rows = RISK_CACHE.slice(0, 50).map(r => `
      <tr>
        <td>${r.employee_id}</td>
        <td>${r.department || ""}</td>
        <td>${r.risk_score.toFixed(1)}</td>
        <td>${r.total_events}</td>
        <td>${r.severe_events}</td>
      </tr>`).join("");
    document.getElementById("emp-body").innerHTML = rows || '<tr><td colspan=5>No risk data</td></tr>';
  } catch (e) { console.error(e); }
}

function renderRisk() {
  const n = parseInt(document.getElementById("top-n").value, 10);
  document.getElementById("top-n-val").innerText = n;
  const top = RISK_CACHE.slice(0, n);
  const maxScore = Math.max(1, ...top.map(r => r.risk_score));
  document.getElementById("risk-bars").innerHTML = top.map(r => {
    const w = Math.max(4, (r.risk_score / maxScore) * 100);
    return `<div class="bar-row">
      <span class="emp">${r.employee_id}</span>
      <span class="bar" style="width:${w}%;"></span>
      <span class="val">${r.risk_score.toFixed(1)}</span>
    </div>`;
  }).join("");
}

async function loadStatus() {
  try {
    const d = await api("/api/status");
    const lines = [
      ["Base models", d.models_loaded.base ? "loaded" : "missing"],
      ["Advanced model", d.models_loaded.advanced ? "loaded" : "missing"],
      ["Preprocessor", d.models_loaded.preprocessor ? "loaded" : "missing"],
      ["Threshold", d.threshold != null ? d.threshold.toFixed(3) : "—"],
      ["n_features", d.n_features != null ? d.n_features : "—"],
      ["Last training", d.last_training || "—"],
    ];
    document.getElementById("status-box").innerHTML = lines.map(l =>
      `<div class="stat-line"><span>${l[0]}</span><span>${l[1]}</span></div>`).join("");
    document.getElementById("files-box").innerHTML = d.output_files.map(f =>
      `<div>${f.path} <span style="color:var(--muted)">(${Math.round(f.size/1024)} KB)</span></div>`).join("");
  } catch (e) { console.error(e); }
}

async function pollPipeline() {
  try {
    const d = await api("/api/pipeline-status");
    document.getElementById("pipeline-indicator").innerText = d.status + (d.action ? ` (${d.action})` : "");
    const logEl = document.getElementById("pipe-log");
    if (logEl) logEl.innerText = (d.logs || []).join("\n");
    document.getElementById("btn-train").disabled = d.status === "running";
    document.getElementById("btn-inf").disabled = d.status === "running";
  } catch (e) { /* ignore */ }
}

async function startTraining() {
  const body = {
    n_rows: parseInt(document.getElementById("train-rows").value, 10),
    anomaly_rate: parseFloat(document.getElementById("train-rate").value)
  };
  await api("/api/train", { method: "POST", body: JSON.stringify(body) });
}

async function startInference() {
  const body = { n_rows: parseInt(document.getElementById("inf-rows").value, 10) };
  await api("/api/inference", { method: "POST", body: JSON.stringify(body) });
}

async function runPredict() {
  const body = {
    employee_id: document.getElementById("p-emp").value,
    role: document.getElementById("p-role").value,
    department: document.getElementById("p-dept").value,
    system: document.getElementById("p-sys").value,
    action_type: document.getElementById("p-act").value,
    device_type: document.getElementById("p-dev").value,
    region: document.getElementById("p-reg").value,
    file_type: "csv",
    data_volume_MB: parseFloat(document.getElementById("p-vol").value),
    records_count: parseInt(document.getElementById("p-rec").value, 10),
    access_time_hour: parseInt(document.getElementById("p-hour").value, 10),
    device_trust_score: parseFloat(document.getElementById("p-trust").value),
    pii_involved: parseInt(document.getElementById("p-pii").value, 10),
    usb_connected: parseInt(document.getElementById("p-usb").value, 10),
    transaction_amount: 0,
    pci_involved: 0
  };
  try {
    const d = await api("/predict", { method: "POST", body: JSON.stringify(body) });
    document.getElementById("pred-score").innerText = (d.final_score * 100).toFixed(1) + "%";
    const p = document.getElementById("pred-priority");
    p.innerText = d.priority; p.className = "pill " + d.priority;
    document.getElementById("pred-scenarios").innerText = (d.scenarios || []).join(", ") || "—";
    document.getElementById("pred-action").innerText = d.recommended_action || "—";
  } catch (e) { alert("Predict failed: " + e.message); }
}

// Skip login if password is unset (server returns 200 without auth).
(async () => {
  try { await (await fetch("/health")).json(); } catch (e) {}
  try {
    const resp = await fetch("/api/status");
    if (resp.ok) { AUTH = { user: "", pass: "" }; showApp(); }
    else { showLogin(); }
  } catch (e) { showLogin(); }
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard_root() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)
