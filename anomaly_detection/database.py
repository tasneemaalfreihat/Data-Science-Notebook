"""SQLAlchemy ORM layer for scored logs, alerts and employee risk."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from logger import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class ScoredLog(Base):
    __tablename__ = "scored_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    employee_id = Column(String(64), index=True, nullable=False)
    timestamp = Column(DateTime, index=True, nullable=False)
    role = Column(String(64))
    department = Column(String(64), index=True)
    system = Column(String(64))
    action_type = Column(String(64))
    device_type = Column(String(64))
    region = Column(String(64))
    data_volume_MB = Column(Float, default=0.0)
    records_count = Column(Integer, default=0)
    pii_involved = Column(Integer, default=0)
    pci_involved = Column(Integer, default=0)
    usb_connected = Column(Integer, default=0)
    is_anomalous = Column(Integer, default=0)
    anomaly_score = Column(Float, default=0.0)
    ensemble_score = Column(Float, default=0.0)
    priority = Column(String(16))
    scenarios = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    employee_id = Column(String(64), index=True, nullable=False)
    timestamp = Column(DateTime, index=True, nullable=False)
    priority = Column(String(16), index=True)
    score = Column(Float, default=0.0)
    action_type = Column(String(64))
    department = Column(String(64))
    scenarios = Column(Text)
    recommended_action = Column(Text)
    acknowledged = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


class EmployeeRisk(Base):
    __tablename__ = "employee_risk"

    id = Column(Integer, primary_key=True, autoincrement=True)
    employee_id = Column(String(64), unique=True, index=True, nullable=False)
    department = Column(String(64))
    role = Column(String(64))
    risk_score = Column(Float, default=0.0)
    total_events = Column(Integer, default=0)
    severe_events = Column(Integer, default=0)
    scenarios = Column(Text)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# ---------------------------------------------------------------------------
# Engine / session helpers
# ---------------------------------------------------------------------------
_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None


def init_db(db_url: Optional[str] = None) -> Engine:
    """Create/return the global engine and ensure schema exists."""
    global _engine, _SessionLocal
    if _engine is not None:
        return _engine

    if db_url is None:
        from config_loader import load_config
        db_url = load_config().paths.db_url

    connect_args: Dict[str, Any] = {}
    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    _engine = create_engine(db_url, future=True, connect_args=connect_args)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    Base.metadata.create_all(_engine)
    logger.info("Database initialized at %s", db_url)
    return _engine


@contextmanager
def get_session() -> Session:
    if _SessionLocal is None:
        init_db()
    session = _SessionLocal()  # type: ignore[misc]
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Bulk insert helpers
# ---------------------------------------------------------------------------
def _safe_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    try:
        return pd.to_datetime(value).to_pydatetime()
    except Exception:
        return datetime.utcnow()


def store_scored_logs(df: pd.DataFrame) -> int:
    """Persist scored logs. Returns the number of rows inserted."""
    if df.empty:
        return 0
    init_db()
    columns = {c.name for c in ScoredLog.__table__.columns}
    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        payload: Dict[str, Any] = {k: row[k] for k in columns if k in df.columns}
        if "timestamp" in payload:
            payload["timestamp"] = _safe_dt(payload["timestamp"])
        if "scenarios" in payload and isinstance(payload["scenarios"], (list, tuple, set)):
            payload["scenarios"] = ",".join(map(str, payload["scenarios"]))
        rows.append(payload)
    with get_session() as session:
        session.bulk_insert_mappings(ScoredLog, rows)
    logger.info("Stored %d scored logs", len(rows))
    return len(rows)


def store_alerts(alerts: Iterable[Dict[str, Any]]) -> int:
    """Persist alerts. Accepts any iterable of dicts."""
    init_db()
    rows: List[Dict[str, Any]] = []
    for a in alerts:
        payload = dict(a)
        if "timestamp" in payload:
            payload["timestamp"] = _safe_dt(payload["timestamp"])
        if isinstance(payload.get("scenarios"), (list, tuple, set)):
            payload["scenarios"] = ",".join(map(str, payload["scenarios"]))
        rows.append(payload)
    if not rows:
        return 0
    with get_session() as session:
        session.bulk_insert_mappings(Alert, rows)
    logger.info("Stored %d alerts", len(rows))
    return len(rows)


def upsert_employee_risk(risk_df: pd.DataFrame) -> int:
    """Upsert employee risk rows. For simplicity we delete then insert."""
    if risk_df.empty:
        return 0
    init_db()
    with get_session() as session:
        session.query(EmployeeRisk).delete()
        rows: List[Dict[str, Any]] = []
        for _, row in risk_df.iterrows():
            payload = row.to_dict()
            if isinstance(payload.get("scenarios"), (list, tuple, set)):
                payload["scenarios"] = ",".join(map(str, payload["scenarios"]))
            rows.append(payload)
        session.bulk_insert_mappings(EmployeeRisk, rows)
    logger.info("Upserted %d employee risk rows", len(risk_df))
    return len(risk_df)


# ---------------------------------------------------------------------------
# Query helpers (used by the API / dashboard)
# ---------------------------------------------------------------------------
def fetch_alerts(priority: Optional[str] = None, limit: int = 500) -> List[Dict[str, Any]]:
    init_db()
    with get_session() as session:
        q = session.query(Alert).order_by(Alert.timestamp.desc())
        if priority and priority.lower() != "all":
            q = q.filter(Alert.priority == priority.lower())
        rows = q.limit(limit).all()
    return [
        {
            "id": r.id,
            "employee_id": r.employee_id,
            "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            "priority": r.priority,
            "score": float(r.score or 0.0),
            "action_type": r.action_type,
            "department": r.department,
            "scenarios": r.scenarios,
            "recommended_action": r.recommended_action,
        }
        for r in rows
    ]


def fetch_employee_risk(limit: int = 200) -> List[Dict[str, Any]]:
    init_db()
    with get_session() as session:
        rows = (
            session.query(EmployeeRisk)
            .order_by(EmployeeRisk.risk_score.desc())
            .limit(limit)
            .all()
        )
    return [
        {
            "employee_id": r.employee_id,
            "department": r.department,
            "role": r.role,
            "risk_score": float(r.risk_score or 0.0),
            "total_events": int(r.total_events or 0),
            "severe_events": int(r.severe_events or 0),
            "scenarios": r.scenarios,
        }
        for r in rows
    ]


def alert_counts() -> Dict[str, int]:
    init_db()
    with get_session() as session:
        result = (
            session.query(Alert.priority, func.count(Alert.id))
            .group_by(Alert.priority)
            .all()
        )
    counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for priority, count in result:
        if priority in counts:
            counts[priority] = int(count)
    return counts
