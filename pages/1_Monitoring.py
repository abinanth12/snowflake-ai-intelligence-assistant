"""Read-only monitoring dashboard for live API requests."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import sys

# This page may be executed with the pages directory as the script root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.monitoring.store import DEFAULT_DB, TelemetryStore
from src.monitoring.summary import summarize

st.set_page_config(page_title="RAG Monitoring", page_icon="📊", layout="wide")
st.title("RAG monitoring")
st.caption("Local API request outcomes, latency and token usage. No question or answer text is stored in telemetry.")

left, right = st.columns([3, 1])
window = left.selectbox("Time range (UTC)", ["Last 24 hours", "Last 7 days", "All recorded requests"])
right.write("")
right.button("Refresh metrics", use_container_width=True)
hours = {"Last 24 hours":24, "Last 7 days":168}.get(window)
since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="milliseconds") if hours else None

if not DEFAULT_DB.is_file():
    st.info("No telemetry database yet. Restart FastAPI with the monitoring update, then ask a question.")
    st.stop()
try:
    rows = TelemetryStore().read(since=since)
except (OSError, sqlite3.Error):
    st.error("Could not read the metrics database. Check the API terminal and refresh.")
    st.stop()
if not rows:
    st.info("No recorded API requests in this time range. Submit a question in the assistant or choose a wider range.")
    st.stop()

s = summarize(rows)
if len(rows) == 5000:
    st.warning("Showing the newest 5,000 requests within the selected range. Metrics are computed from these rows.")
else:
    st.caption(f"Showing {len(rows):,} recorded requests. Times are UTC.")

def seconds(value):
    return f"{value:.2f} s" if value is not None else "—"

def percent(value):
    return f"{value:.1%}" if value is not None else "—"

cols = st.columns(4)
cols[0].metric("API requests", f"{s['total']:,}")
cols[1].metric("Structured answers", f"{s['answered']:,}")
cols[2].metric("Abstentions", f"{s['abstained']:,}")
cols[3].metric("HTTP errors", f"{s['errors']:,}")

st.divider()
cols = st.columns(4)
cols[0].metric("Mean API latency", seconds(s["mean_http_seconds"]))
cols[1].metric("P95 API latency", seconds(s["p95_http_seconds"]))
cols[2].metric("Mean generation", seconds(s["mean_generation_seconds"]))
cols[3].metric("Valid citation IDs", percent(s["citation_id_rate"]))
st.caption(
    "API latency measures processing through response preparation, excludes telemetry writes and client transfer. "
    "P95 uses nearest rank; small samples are noisy. Citation rate measures valid identifiers, not factual accuracy."
)

df = pd.DataFrame(rows)
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
chronological = df.iloc[::-1].reset_index(drop=True)
chronological.index = pd.RangeIndex(start=1, stop=len(df)+1, name="Request")
a, b = st.columns([2, 1])
with a:
    st.subheader("Latency by request")
    st.line_chart(chronological[["http_seconds","retrieval_seconds","generation_seconds"]].rename(columns={
        "http_seconds":"API (s)", "retrieval_seconds":"Retrieval (s)", "generation_seconds":"Generation (s)"
    }))
    st.caption("Missing pipeline timings remain blank; fast rejection paths may have zero generation time.")
with b:
    st.subheader("Request outcomes")
    counts = pd.DataFrame(list(s["outcome_counts"].items()), columns=["Outcome","Requests"]).set_index("Outcome")
    st.bar_chart(counts)

st.subheader("Generation and routing")
cols = st.columns(4)
cols[0].metric("Prompt tokens", f"{s['prompt_tokens']:,}")
cols[1].metric("Output tokens", f"{s['generated_tokens']:,}")
cols[2].metric("Scope guard blocks", f"{s['scope_guard_count']:,}")
cols[3].metric("Abstention rate", percent(s["abstention_rate"]))
st.caption(
    f"Token counts are measured for {s['token_measured_requests']} of {s['total']} requests. "
    "Abstention rate uses answered and abstained HTTP 200 responses only. "
    "Abstention appropriateness and answer correctness require labeled evaluation."
)

st.subheader("Recent requests")
view = df[[
    "timestamp_utc", "request_id", "outcome", "http_status", "http_seconds",
    "retrieval_seconds", "generation_seconds", "prompt_tokens", "generated_tokens"
]].copy()
view["timestamp_utc"] = view["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
view = view.rename(columns={
    "timestamp_utc":"Completed (UTC)", "request_id":"Request ID", "outcome":"Outcome",
    "http_status":"HTTP", "http_seconds":"API (s)", "retrieval_seconds":"Retrieval (s)",
    "generation_seconds":"Generation (s)", "prompt_tokens":"Input tokens", "generated_tokens":"Output tokens",
})
st.dataframe(view.head(100), hide_index=True, use_container_width=True)
st.download_button("Export selected metrics (CSV)", data=df.to_csv(index=False).encode("utf-8"),
                   file_name="rag_request_metrics.csv", mime="text/csv")
