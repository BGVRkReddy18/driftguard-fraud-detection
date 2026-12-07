"""DriftGuard live monitoring dashboard.

    streamlit run dashboard/app.py

Replays transactions the model has never seen as a live feed, optionally with a simulated change
in fraud behaviour, and shows how the system detects it and adapts.
Set DG_API_URL (e.g. http://api:8000) to go through the REST API instead of an in-process model.
"""
from __future__ import annotations
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from driftguard.data import load_ulb            # noqa: E402
from driftguard.replay import Replayer, ApiClient   # noqa: E402
from driftguard.service import FraudService     # noqa: E402

MODEL = os.environ.get("DG_MODEL", "artifacts/model.joblib")
META = os.path.join(os.path.dirname(MODEL), "metadata.json")
DATA = os.environ.get("DG_DATA", "creditcard.csv")
API = os.environ.get("DG_API_URL")

st.set_page_config(page_title="DriftGuard · Fraud Monitor", page_icon="🛡️", layout="wide")


@st.cache_data(show_spinner="Loading transactions…")
def data(path):
    return load_ulb(path)


def missing(msg):
    st.error(msg)
    st.stop()


if not os.path.exists(DATA):
    missing(f"Dataset not found at `{DATA}`. Download creditcard.csv from Kaggle (see README).")
if not API and not os.path.exists(MODEL):
    missing(f"No trained model at `{MODEL}`. Run `python -m driftguard.train` first.")

meta = json.load(open(META)) if os.path.exists(META) else {}
df = data(DATA)
train_rows = meta.get("train_rows", int(0.3 * len(df)))

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛡️ DriftGuard")
st.sidebar.caption("Real-time fraud detection that adapts when fraud patterns change.")
scenario = st.sidebar.selectbox("Fraud behaviour", ["sudden", "gradual", "none"],
                                format_func={"sudden": "Changes suddenly (simulated)",
                                             "gradual": "Changes gradually (simulated)",
                                             "none": "Unchanged (real data as-is)"}.get)
speed = st.sidebar.select_slider("Transactions per refresh", [200, 500, 1000, 2000, 5000], value=1000)
max_rows = st.sidebar.select_slider("Transactions to replay", [20000, 50000, 100000, len(df) - train_rows],
                                    value=100000)
delay_h = st.sidebar.slider("Chargeback delay (hours)", 0.0, 12.0, 6.0, 0.5,
                            help="Non-alerted frauds are only confirmed this much later.")
c1, c2 = st.sidebar.columns(2)
start = c1.button("▶ Start / reset", type="primary", width="stretch")
pause = c2.toggle("Pause", value=False)
st.sidebar.markdown(f"**Mode:** {'REST API at ' + API if API else 'in-process model'}")
if meta:
    st.sidebar.markdown(f"**Model:** `{meta.get('model_version')}`  \n"
                        f"Trained on the oldest {meta.get('train_rows', 0):,} transactions  \n"
                        f"Validation PR-AUC: {meta.get('validation', {}).get('pr_auc_blend', float('nan')):.3f}")

if start or "rep" not in st.session_state:
    svc = ApiClient(API) if API else FraudService.load(MODEL)
    st.session_state.rep = Replayer(df, train_rows, svc, scenario, label_delay_h=delay_h, max_rows=max_rows)
    st.session_state.running = bool(start)
rep: Replayer = st.session_state.rep

# ------------------------------------------------------------------ header + KPIs
st.title("Fraud monitoring — live replay")
st.caption("Each transaction is scored the moment it arrives. Confirmed outcomes come back later: "
           "after ~1 h for alerts the fraud team reviews, and after the chargeback delay for the rest.")
if not st.session_state.get("running"):
    st.info("Pick a scenario on the left and press **Start**.")

stats = rep.svc.stats()
f = rep.frame()
k = st.columns(6)
k[0].metric("Transactions", f"{stats['transactions_scored']:,}")
k[1].metric("Alerts", f"{stats['alerts']:,}", f"{100 * stats['alert_rate']:.2f}% of traffic", delta_color="off")
caught = int((f.alert & (f.fraud == 1)).sum()) if len(f) else 0
total = int(f.fraud.sum()) if len(f) else 0
k[2].metric("Frauds caught", f"{caught} / {total}")
k[3].metric("Alert precision", "–" if stats["precision"] is None else f"{100 * stats['precision']:.0f}%")
k[4].metric("Drift alarms", stats["drift_alarms"])
k[5].metric("Model updates", stats["model_switches"])
st.progress(rep.i / rep.n, text=f"{rep.i:,} / {rep.n:,} transactions replayed")

# ------------------------------------------------------------------ charts
left, right = st.columns([3, 2])
with left:
    st.subheader("Fraud catch rate over time")
    fig = go.Figure()
    if len(f) > 2000:
        w = 10000
        fr = f.fraud.rolling(w, min_periods=2000).sum()
        cr = (f.fraud * f.alert).rolling(w, min_periods=2000).sum()
        rate = cr / fr.replace(0, np.nan)
        fig.add_trace(go.Scatter(x=f.position, y=rate, name="Frauds caught (rolling)", line=dict(width=2)))
        fig.add_trace(go.Scatter(x=f.position, y=f.drift, name="Simulated change", fill="tozeroy",
                                 line=dict(width=0), opacity=0.25, yaxis="y"))
    drift = rep.svc.drift()
    for ev in drift["events"]:
        if ev["type"] == "drift_alarm":
            fig.add_vline(x=ev["at_transaction"] - 1, line_dash="dash", line_color="#d62728")
        elif ev["type"] == "model_switch":
            fig.add_vline(x=ev["at_transaction"] - 1, line_dash="dot", line_color="#2ca02c")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 1.05]),
                      xaxis_title="Transaction #", legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    st.caption("Red dashed lines: drift alarms. Green dotted lines: model replaced by a retrained one.")
with right:
    st.subheader("Input data drift (PSI)")
    psi = drift.get("psi") or {}
    if psi:
        s = pd.Series(psi).sort_values(ascending=False).head(12)
        colors = ["#d62728" if v > drift["psi_warn"] else "#1f77b4" for v in s.values]
        fig2 = go.Figure(go.Bar(x=s.values[::-1], y=s.index[::-1], orientation="h", marker_color=colors[::-1]))
        fig2.add_vline(x=drift["psi_warn"], line_dash="dash")
        fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="PSI vs training data")
        st.plotly_chart(fig2, width="stretch")
        st.caption("PSI above 0.2 (red) = that feature's distribution has shifted. "
                   "Card data also shifts with the time of day, so this is a warning, not a trigger.")
    else:
        st.write("Waiting for data…")

a, b = st.columns([3, 2])
with a:
    st.subheader("Latest alerts")
    st.dataframe(pd.DataFrame(list(rep.alerts)[:15]), width="stretch", hide_index=True)
with b:
    st.subheader("System events")
    ev = pd.DataFrame(drift["events"])
    if len(ev):
        ev = ev.drop(columns=["time", "pr_auc_live", "pr_auc_candidate"], errors="ignore").iloc[::-1]
        ev["detectors"] = ev.get("detectors", pd.Series(dtype=object)).apply(
            lambda v: ", ".join(v) if isinstance(v, (list, tuple)) else "")
        ev = ev.fillna("")
        st.dataframe(ev, width="stretch", hide_index=True)
    else:
        st.write("No drift alarms yet.")

# ------------------------------------------------------------------ loop
if st.session_state.get("running") and not pause and not rep.done:
    rep.step(speed)
    time.sleep(0.05)
    st.rerun()
elif rep.done:
    st.success("Replay finished.")
