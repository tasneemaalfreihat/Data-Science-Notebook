"""Streamlit alternative dashboard for the anomaly detection system.

Run with::

    streamlit run dashboard.py
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from config_loader import load_config
from database import alert_counts, fetch_alerts, fetch_employee_risk, init_db
from logger import get_logger

logger = get_logger(__name__)

st.set_page_config(page_title="Insider Threat Detection", layout="wide")


@st.cache_resource(show_spinner=False)
def _init() -> None:
    init_db()


_init()


def _load_scored() -> pd.DataFrame:
    cfg = load_config().paths
    scored = os.path.join(cfg.output_dir, "scored_test.csv")
    if os.path.exists(scored):
        return pd.read_csv(scored)
    return pd.DataFrame()


def overview_tab() -> None:
    df = _load_scored()
    counts = alert_counts()
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Total records", len(df))
    col_b.metric("Anomalies", int(df["is_anomalous"].sum()) if "is_anomalous" in df else 0)
    col_c.metric("Critical alerts", counts.get("critical", 0))
    col_d.metric("High alerts", counts.get("high", 0))

    if df.empty:
        st.info("No scored data available yet. Run the training pipeline.")
        return

    score_col = "ensemble_score" if "ensemble_score" in df.columns else "anomaly_score"
    fig = px.histogram(df, x=score_col, color="is_anomalous", nbins=30,
                       title="Score distribution", barmode="overlay")
    st.plotly_chart(fig, use_container_width=True)

    if "department" in df.columns:
        dept = df[df["is_anomalous"] == 1]["department"].value_counts().reset_index()
        dept.columns = ["department", "count"]
        st.plotly_chart(px.bar(dept, x="department", y="count",
                               title="Anomalies by department"),
                        use_container_width=True)


def alerts_tab() -> None:
    choice = st.selectbox("Priority", ["all", "critical", "high", "medium", "low"])
    rows = fetch_alerts(priority=choice, limit=500)
    if not rows:
        st.info("No alerts yet.")
        return
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, height=500)


def employees_tab() -> None:
    rows = fetch_employee_risk(limit=200)
    if not rows:
        st.info("No employee risk scores yet.")
        return
    df = pd.DataFrame(rows)
    top_n = st.slider("Top N", 10, 100, 25)
    top = df.head(top_n)
    fig = px.bar(top, x="risk_score", y="employee_id", orientation="h",
                 color="risk_score", color_continuous_scale="RdYlGn_r",
                 title="Top employees by risk score")
    fig.update_layout(yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df, use_container_width=True, height=400)


def control_tab() -> None:
    st.write("Use the FastAPI dashboard (http://localhost:8000/) for training controls.")
    out_dir = load_config().paths.output_dir
    st.subheader("Output files")
    if os.path.isdir(out_dir):
        for name in sorted(os.listdir(out_dir)):
            path = os.path.join(out_dir, name)
            if os.path.isfile(path):
                size_kb = round(os.path.getsize(path) / 1024, 1)
                st.write(f"`{name}` — {size_kb} KB")


def main() -> None:
    st.title("Insider Threat Detection — Streamlit UI")
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Alerts", "Employees", "Control"])
    with tab1:
        overview_tab()
    with tab2:
        alerts_tab()
    with tab3:
        employees_tab()
    with tab4:
        control_tab()


if __name__ == "__main__":
    main()
