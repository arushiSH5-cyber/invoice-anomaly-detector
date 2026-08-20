"""Streamlit dashboard: generate or upload AP invoices, run the detection
pipeline, and review a ranked "worth a human look" queue with the reason
each invoice was flagged.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.anomaly import build_anomaly_features, score_anomalies
from src.data_gen import AnomalyConfig, generate_invoices, load_invoices
from src.duplicates import DuplicateConfig, aggregate_duplicate_scores, find_near_duplicate_pairs
from src.scoring import build_review_queue, evaluate, evaluate_by_fraud_type

st.set_page_config(page_title="Invoice Anomaly Detector", layout="wide")
st.title("Invoice Anomaly Detector")
st.caption("Catches duplicate and suspicious accounts-payable invoices that exact-match filters miss.")


@st.cache_data(show_spinner=False)
def _generate(seed: int, n_vendors: int) -> pd.DataFrame:
    return generate_invoices(AnomalyConfig(seed=seed, n_vendors=n_vendors))


@st.cache_data(show_spinner="Running fuzzy + semantic duplicate detection...")
def _run_duplicates(invoices: pd.DataFrame, max_days_apart: int, flag_threshold: float) -> pd.DataFrame:
    cfg = DuplicateConfig(max_days_apart=max_days_apart, flag_threshold=flag_threshold)
    return find_near_duplicate_pairs(invoices, config=cfg)


@st.cache_data(show_spinner="Scoring anomalies...")
def _run_anomaly(invoices: pd.DataFrame, contamination: float) -> pd.DataFrame:
    from src.anomaly import AnomalyDetectorConfig

    feats = build_anomaly_features(invoices)
    return score_anomalies(feats, AnomalyDetectorConfig(contamination=contamination))


with st.sidebar:
    st.header("Data source")
    source = st.radio("Invoices from:", ["Generate synthetic", "Upload CSV"])

    if source == "Generate synthetic":
        seed = st.number_input("Random seed", value=42, step=1)
        n_vendors = st.slider("Number of vendors", 5, 25, 15)
        invoices = _generate(int(seed), int(n_vendors))
    else:
        uploaded = st.file_uploader("Upload invoice CSV", type="csv")
        if uploaded is None:
            st.info("Expected columns: invoice_id, vendor_name, amount, invoice_date, description.")
            st.stop()
        uploaded_path = "data/_uploaded.csv"
        with open(uploaded_path, "wb") as f:
            f.write(uploaded.getbuffer())
        invoices = load_invoices(uploaded_path)

    st.header("Detection settings")
    max_days_apart = st.slider("Duplicate search window (days)", 7, 180, 60)
    flag_threshold = st.slider("Duplicate flag threshold", 0.5, 0.95, 0.72, 0.01)
    contamination = st.slider("Expected anomaly rate", 0.02, 0.25, 0.08, 0.01)
    top_k = st.slider("Review queue size (k)", 10, 200, 50)

has_labels = "label" in invoices.columns and invoices["label"].notna().any() and invoices["label"].sum() > 0

st.subheader("Dataset")
c1, c2, c3 = st.columns(3)
c1.metric("Total invoices", len(invoices))
c2.metric("Vendors", invoices["vendor_name"].nunique())
c3.metric("Planted suspicious (ground truth)", int(invoices["label"].sum()) if has_labels else "n/a")

pairs = _run_duplicates(invoices, max_days_apart, flag_threshold)
dup_scores = aggregate_duplicate_scores(invoices, pairs)
anomaly_scored = _run_anomaly(invoices, contamination)
queue = build_review_queue(invoices, anomaly_scored, dup_scores)

st.subheader(f"Review queue (top {top_k} by risk score)")
display_cols = ["invoice_id", "vendor_name", "amount", "invoice_date", "risk_score", "why"]
if has_labels:
    display_cols.insert(1, "label")
st.dataframe(queue.head(top_k)[display_cols], use_container_width=True, hide_index=True)

st.subheader("Risk score distribution")
fig = px.histogram(queue, x="risk_score", color="label" if has_labels else None, nbins=40)
st.plotly_chart(fig, use_container_width=True)

if has_labels:
    st.subheader("Detection performance (evaluated against planted ground truth)")
    metrics = evaluate(queue, ks=(10, 25, 50, 100, min(200, len(queue))))
    st.dataframe(metrics, use_container_width=True, hide_index=True)

    by_type = evaluate_by_fraud_type(queue, k=top_k)
    st.caption(f"Recall by fraud pattern, within top {top_k}")
    st.dataframe(by_type, use_container_width=True, hide_index=True)
else:
    st.info("Upload data has no ground-truth labels — showing the ranked queue only, no evaluation metrics.")

with st.expander("All flagged near-duplicate pairs"):
    st.dataframe(pairs, use_container_width=True, hide_index=True)
