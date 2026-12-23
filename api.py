"""FastAPI backend exposing the LangGraph market research workflow and persisted runs."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from market_research.config import get_settings
from market_research.graph import get_mermaid_diagram, get_run_state, run_research
from market_research.tools import safe_thread_dir, sanitize_ticker, validate_thread_id

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Market Research LangGraph API",
    version="0.1.0",
    description="Parallel Send fan-out, grounded reflection loop, and SQLite-checkpointed market research reports.",
)


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=5, max_length=500)
    tickers: list[str] = Field(default_factory=list, max_length=5)
    period: Literal["1mo", "3mo", "6mo", "1y"] = "3mo"
    thread_id: str | None = Field(default=None, max_length=48)
    demo_mode: bool | None = None

    @field_validator("tickers")
    @classmethod
    def _validate_tickers(cls, values: list[str]) -> list[str]:
        return [sanitize_ticker(v) for v in values]

    @field_validator("thread_id")
    @classmethod
    def _validate_thread(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_thread_id(value)


def _chart_urls_and_sanitized_report(report: dict, thread_id: str) -> tuple[list[str], dict]:
    """Convert server-local chart paths into safe HTTP URLs without leaking filesystem paths."""
    chart_urls: list[str] = []
    out_root = Path(settings.output_dir).resolve()
    for path_str in report.get("chart_paths", []):
        p = Path(path_str).resolve()
        if out_root in p.parents and p.suffix.lower() == ".png":
            chart_urls.append(f"/charts/{quote(thread_id, safe='')}/{quote(p.name, safe='')}")
    sanitized = {**report, "chart_paths": [Path(p).name for p in report.get("chart_paths", [])]}
    return chart_urls, sanitized


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "resolved_provider": settings.resolved_provider(),
        "checkpoint_db": Path(settings.checkpoint_db_path).name,
    }


@app.post("/api/v1/research")
def create_research(payload: ResearchRequest) -> dict:
    thread_id = payload.thread_id or f"run-{uuid.uuid4().hex[:8]}"
    try:
        state = run_research(
            query=payload.query,
            tickers=payload.tickers,
            period=payload.period,
            thread_id=thread_id,
            demo_mode=payload.demo_mode,
            settings=settings,
        )
        report = state["final_report"]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Research workflow failed for thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="Research workflow failed. Check server logs.")

    chart_urls, public_report = _chart_urls_and_sanitized_report(report, thread_id)
    return {
        "thread_id": thread_id,
        "report": public_report,
        "chart_urls": chart_urls,
        "trace_log": state.get("trace_log", []),
        "errors": state.get("errors", []),
    }


@app.get("/api/v1/runs/{thread_id}")
def read_run(thread_id: str) -> dict:
    try:
        valid_id = validate_thread_id(thread_id)
        state = get_run_state(valid_id, settings=settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Failed reading checkpoint for thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="Failed to load saved run.")

    if state is None:
        raise HTTPException(status_code=404, detail=f"Run '{valid_id}' not found.")

    final_report = state.get("final_report")
    chart_urls: list[str] = []
    if final_report:
        chart_urls, final_report = _chart_urls_and_sanitized_report(final_report, valid_id)
    return {
        "thread_id": valid_id,
        "final_report": final_report,
        "chart_urls": chart_urls,
        "trace_log": state.get("trace_log", []),
        "errors": state.get("errors", []),
        "revision_count": state.get("revision_count", 0),
    }


@app.get("/charts/{thread_id}/{filename}")
def get_chart(thread_id: str, filename: str) -> FileResponse:
    try:
        thread_dir = safe_thread_dir(settings.output_dir, thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if Path(filename).name != filename or not filename.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid chart filename.")
    target = (thread_dir / filename).resolve()
    if thread_dir not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Chart not found.")
    return FileResponse(target, media_type="image/png")


@app.get("/api/v1/graph/mermaid")
def read_graph_mermaid() -> dict:
    return {"mermaid": get_mermaid_diagram(settings=settings)}
