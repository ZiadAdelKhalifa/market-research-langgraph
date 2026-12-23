"""LangGraph State definitions with safe resettable reducers for parallel Send fan-out."""

from typing import Annotated, TypedDict

RESET_KEY = "__reset__"


def reset_list(items: list[dict] | list[str] | None = None) -> dict:
    """Signal a resettable reducer to clear prior checkpoint values on a new run."""
    return {RESET_KEY: True, "items": list(items or [])}


def _merge_or_reset(existing: list | None, update: list | dict | None) -> list:
    """Merge parallel list updates, or replace state when a reset sentinel is passed."""
    current = list(existing or [])
    if update is None:
        return current
    if isinstance(update, dict) and update.get(RESET_KEY):
        return list(update.get("items", []))
    if isinstance(update, list):
        return current + update
    return current


class ResearchState(TypedDict, total=False):
    """Shared state passed across every node in the StateGraph.

    Parallel ``Send`` workers return plain lists which concatenate safely.
    ``planner`` emits ``reset_list()`` so reusing a ``thread_id`` never leaks
    prior snapshots, findings, traces, or errors.
    """

    query: str
    requested_tickers: list[str]
    period: str
    thread_id: str
    provider_used: str
    demo_mode: bool

    plan: dict
    market_snapshots: Annotated[list[dict], _merge_or_reset]
    search_findings: Annotated[list[dict], _merge_or_reset]
    analysis: dict
    chart_paths: list[str]

    draft_report: str
    draft_title: str
    draft_summary: str
    review_verdict: dict | None
    revision_count: int
    max_revisions: int
    final_report: dict | None

    trace_log: Annotated[list[str], _merge_or_reset]
    errors: Annotated[list[str], _merge_or_reset]


class TickerWorkerState(TypedDict):
    ticker: str
    period: str
    demo_mode: bool


class SearchWorkerState(TypedDict):
    search_query: str
    max_results: int
    demo_mode: bool
