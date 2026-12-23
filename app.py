"""Streamlit dashboard for running and inspecting LangGraph market research reports."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

import httpx
import streamlit as st

from market_research.config import get_settings
from market_research.graph import get_mermaid_diagram, get_run_state, run_research

st.set_page_config(page_title="Market Research Assistant (LangGraph)", page_icon="📈", layout="wide")

settings = get_settings()
USE_API = os.getenv("USE_API", "false").lower() == "true"
API_BASE = settings.api_base_url.rstrip("/")

st.title("📈 Multi-Agent Financial Market Research Assistant")
st.caption(
    "LangGraph StateGraph • Parallel `Send` Fan-Out • Prompt-Injection Sanitizer • "
    "Grounded Reflection Loop • Persistent SQLite Checkpointer"
)


@st.cache_data(show_spinner=False)
def _cached_mermaid() -> str:
    if USE_API:
        resp = httpx.get(f"{API_BASE}/api/v1/graph/mermaid", timeout=10.0)
        resp.raise_for_status()
        return resp.json()["mermaid"]
    return get_mermaid_diagram(settings=settings)


def _strip_local_chart_markdown(md: str) -> str:
    return re.sub(
        r"^\s*(?:[-*]\s+)?!\[[^\]]*\]\(([^)]+\.png)\)\s*$",
        r"- *(See `\1` in the Charts tab)*",
        md,
        flags=re.M,
    )


with st.sidebar:
    st.header("Research Parameters")
    default_demo = settings.resolved_provider() == "demo"
    demo_mode = st.toggle(
        "Offline Demo Mode (zero API keys)",
        value=default_demo,
        help="Uses deterministic synthetic price series and mock web findings.",
    )
    period = st.selectbox("Lookback Period", ["1mo", "3mo", "6mo", "1y"], index=1)
    tickers_raw = st.text_input(
        "Tickers (optional, comma-separated, max 5)",
        value="",
        help="Leave empty to auto-detect companies from your question (e.g. 'Apple vs Tesla'). Filled tickers override the question.",
    )
    st.divider()
    st.subheader("Load Saved Checkpoint")
    replay_id = st.text_input("Thread ID", value="")
    if st.button("Load Saved Checkpoint"):
        tid = replay_id.strip()
        if not tid:
            st.warning("Enter a Thread ID first.")
        else:
            try:
                if USE_API:
                    resp = httpx.get(f"{API_BASE}/api/v1/runs/{tid}", timeout=15.0)
                    if resp.status_code == 404:
                        st.error("No saved checkpoint found for that Thread ID.")
                    else:
                        resp.raise_for_status()
                        payload = resp.json()
                        st.session_state["last_state"] = {
                            "final_report": payload["final_report"],
                            "chart_urls": payload.get("chart_urls", []),
                            "trace_log": payload.get("trace_log", []),
                            "errors": payload.get("errors", []),
                        }
                        st.success(f"Loaded run `{tid}`.")
                else:
                    saved = get_run_state(tid, settings=settings)
                    if saved and saved.get("final_report"):
                        st.session_state["last_state"] = saved
                        st.success(f"Loaded run `{tid}` from SQLite.")
                    else:
                        st.error("No saved checkpoint found for that Thread ID.")
            except Exception as exc:
                st.error(f"Could not load checkpoint: {exc}")

query = st.text_area(
    "Research Question",
    value="Compare NVDA, MSFT, and AMD performance, growth catalysts, valuation, and key risks.",
    height=90,
)

if st.button("Run LangGraph Pipeline", type="primary"):
    clean_query = query.strip()
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
    if len(clean_query) < 5:
        st.error("Please enter a research question (at least 5 characters).")
    elif len(tickers) > 5:
        st.error("Please specify at most 5 tickers.")
    else:
        thread_id = f"ui-{uuid.uuid4().hex[:8]}"
        try:
            with st.spinner("Executing parallel research workers, charts, writer, and grounded reviewer..."):
                if USE_API:
                    resp = httpx.post(
                        f"{API_BASE}/api/v1/research",
                        json={
                            "query": clean_query,
                            "tickers": tickers,
                            "period": period,
                            "thread_id": thread_id,
                            "demo_mode": demo_mode,
                        },
                        timeout=120.0,
                    )
                    if resp.status_code >= 400:
                        st.error(resp.json().get("detail", resp.text))
                        st.stop()
                    payload = resp.json()
                    st.session_state["last_state"] = {
                        "final_report": payload["report"],
                        "chart_urls": payload.get("chart_urls", []),
                        "trace_log": payload.get("trace_log", []),
                        "errors": payload.get("errors", []),
                    }
                else:
                    st.session_state["last_state"] = run_research(
                        query=clean_query,
                        tickers=tickers,
                        period=period,
                        thread_id=thread_id,
                        demo_mode=demo_mode,
                        settings=settings,
                    )
        except Exception as exc:
            st.error(f"Pipeline execution failed: {exc}")

state = st.session_state.get("last_state")
if state and state.get("final_report"):
    report = state["final_report"]
    verdict = report["verdict"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Thread ID", report["thread_id"])
    c2.metric("Provider", report["provider_used"].upper())
    c3.metric("QA Score", f"{verdict['score']} / 10")
    c4.metric("Revisions", report["revision_count"])

    tab_report, tab_charts, tab_trace, tab_graph = st.tabs(
        ["Executive Report", "Charts", "QA Checks & Trace", "LangGraph Topology"]
    )

    with tab_report:
        st.markdown(_strip_local_chart_markdown(report["markdown_body"]))

    with tab_charts:
        chart_urls = state.get("chart_urls", [])
        if USE_API and chart_urls:
            for url in chart_urls:
                st.image(f"{API_BASE}{url}", caption=Path(url).name, width="stretch")
        else:
            chart_paths = [Path(p) for p in report.get("chart_paths", []) if Path(p).exists()]
            if not chart_paths:
                st.info("No charts were generated for this run.")
            for cp in chart_paths:
                st.image(str(cp), caption=cp.name, width="stretch")

    with tab_trace:
        st.subheader("Deterministic Grounding Checks")
        st.json(verdict.get("deterministic_checks", {}))
        if verdict.get("issues"):
            st.warning("Reviewer issues: " + "; ".join(verdict["issues"]))
        st.subheader("Execution Trace Log")
        for line in state.get("trace_log", []):
            st.code(line, language="text")
        if state.get("errors"):
            st.error("\n".join(state["errors"]))

    with tab_graph:
        try:
            st.code(_cached_mermaid(), language="mermaid")
        except Exception as exc:
            st.warning(f"Could not render Mermaid diagram: {exc}")
