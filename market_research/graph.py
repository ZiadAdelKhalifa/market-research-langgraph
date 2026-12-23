"""LangGraph StateGraph assembly with Send fan-out, reflection loop, and SQLite checkpointing."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from market_research.config import Settings, get_settings
from market_research.llm import build_chat_model
from market_research.nodes import make_nodes
from market_research.state import ResearchState
from market_research.tools import validate_thread_id

_UNSET: object = object()


def build_graph(
    settings: Settings | None = None,
    llm: BaseChatModel | None | object = _UNSET,
    checkpointer=None,
    override_nodes: dict | None = None,
):
    """Compile the multi-agent financial research StateGraph.

    Pass ``llm=None`` explicitly to disable live LLM construction (e.g. demo mode,
    Mermaid export, or read-only checkpoint inspection).

    Graph topology:
        START -> planner --(Send fan-out)--> fetch_ticker[*] + search_web[*]
              -> analyst -> chart -> writer -> reviewer
              --(conditional: retry writer or finalize)--> finalize -> END
    """
    cfg = settings or get_settings()
    active_llm = build_chat_model(cfg) if llm is _UNSET else llm
    nodes = make_nodes(cfg, active_llm)  # type: ignore[arg-type]
    if override_nodes:
        unknown = set(override_nodes) - set(nodes)
        if unknown:
            raise ValueError(f"Unknown node override(s): {sorted(unknown)}")
        nodes.update(override_nodes)

    def dispatch_research(state: ResearchState) -> list[Send] | str:
        plan = state.get("plan", {})
        tickers = plan.get("tickers", [])
        queries = plan.get("search_queries", [])
        period = plan.get("period", state.get("period", "3mo"))
        demo = bool(state.get("demo_mode", False)) or active_llm is None

        sends: list[Send] = [
            Send("fetch_ticker", {"ticker": t, "period": period, "demo_mode": demo})
            for t in tickers
        ]
        sends.extend(
            Send(
                "search_web",
                {"search_query": q, "max_results": cfg.max_search_results, "demo_mode": demo},
            )
            for q in queries
        )
        return sends if sends else "analyst"

    def route_after_review(state: ResearchState) -> str:
        verdict = state.get("review_verdict") or {}
        checks = verdict.get("deterministic_checks") or {}
        # Do not burn writer retries when upstream market data fetches all failed.
        if not checks.get("has_market_data", True):
            return "finalize"
        passed = bool(verdict.get("passed", False))
        revision_count = int(state.get("revision_count", 0))
        max_revisions = int(state.get("max_revisions", cfg.max_revisions))
        if not passed and revision_count < max_revisions:
            return "writer"
        return "finalize"

    builder = StateGraph(ResearchState)
    for name, fn in nodes.items():
        builder.add_node(name, fn)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", dispatch_research, ["fetch_ticker", "search_web", "analyst"])
    builder.add_edge("fetch_ticker", "analyst")
    builder.add_edge("search_web", "analyst")
    builder.add_edge("analyst", "chart")
    builder.add_edge("chart", "writer")
    builder.add_edge("writer", "reviewer")
    builder.add_conditional_edges("reviewer", route_after_review, {"writer": "writer", "finalize": "finalize"})
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)


@contextmanager
def open_sqlite_checkpointer(
    settings: Settings | None = None,
    create_if_missing: bool = True,
) -> Iterator[SqliteSaver | None]:
    """Open a persistent SQLite checkpointer with busy timeout and clean handle close."""
    cfg = settings or get_settings()
    db_path = Path(cfg.checkpoint_db_path)
    if not create_if_missing and not db_path.exists():
        yield None
        return
    cfg.ensure_dirs()
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()


def run_research(
    query: str,
    tickers: list[str] | None = None,
    period: str = "3mo",
    thread_id: str = "default",
    demo_mode: bool | None = None,
    settings: Settings | None = None,
) -> dict:
    """Execute the full research graph with SQLite checkpoint persistence."""
    cfg = settings or get_settings()
    valid_thread_id = validate_thread_id(thread_id)
    cfg.ensure_dirs()

    if demo_mode is True:
        provider = "demo"
    elif demo_mode is False:
        alt_cfg = cfg.model_copy(update={"demo_mode": False, "llm_provider": "auto" if cfg.llm_provider == "demo" else cfg.llm_provider})
        provider = alt_cfg.resolved_provider()
        cfg = alt_cfg
    else:
        provider = cfg.resolved_provider()

    use_demo = provider == "demo"
    llm = None if use_demo else build_chat_model(cfg)

    initial_state: ResearchState = {
        "query": query,
        "requested_tickers": tickers or [],
        "period": period,
        "thread_id": valid_thread_id,
        "provider_used": provider,
        "demo_mode": use_demo,
    }
    config = {"configurable": {"thread_id": valid_thread_id}}
    with open_sqlite_checkpointer(cfg, create_if_missing=True) as saver:
        graph = build_graph(settings=cfg, llm=llm, checkpointer=saver)
        return graph.invoke(initial_state, config=config)


def get_run_state(thread_id: str, settings: Settings | None = None) -> dict | None:
    """Load persisted checkpoint state for a previous thread_id without creating empty DB files."""
    cfg = settings or get_settings()
    valid_thread_id = validate_thread_id(thread_id)
    with open_sqlite_checkpointer(cfg, create_if_missing=False) as saver:
        if saver is None:
            return None
        graph = build_graph(settings=cfg, llm=None, checkpointer=saver)
        snap = graph.get_state({"configurable": {"thread_id": valid_thread_id}})
        if not snap or not snap.values:
            return None
        return dict(snap.values)


def get_mermaid_diagram(settings: Settings | None = None) -> str:
    """Return the live LangGraph topology as Mermaid source without requiring LLM keys."""
    graph = build_graph(settings=settings, llm=None, checkpointer=None)
    return graph.get_graph(xray=True).draw_mermaid()
