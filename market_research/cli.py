"""Command-line entrypoint for running the LangGraph market research assistant."""

from __future__ import annotations

import argparse
import logging
import uuid

from market_research.config import get_settings
from market_research.graph import get_mermaid_diagram, run_research


def main() -> None:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Multi-Agent Financial Market Research Assistant (LangGraph)")
    parser.add_argument("--query", default="Compare NVDA and MSFT performance, catalysts, and risks")
    parser.add_argument("--tickers", nargs="*", default=[])
    parser.add_argument("--period", choices=["1mo", "3mo", "6mo", "1y"], default="3mo")
    parser.add_argument("--thread-id", default=f"cli-{uuid.uuid4().hex[:8]}")
    parser.add_argument("--demo", action="store_true", help="Force offline deterministic demo mode (zero API keys)")
    parser.add_argument("--mermaid", action="store_true", help="Print the LangGraph Mermaid diagram and exit")
    args = parser.parse_args()

    if args.mermaid:
        print(get_mermaid_diagram(settings=settings))
        return

    state = run_research(
        query=args.query,
        tickers=args.tickers,
        period=args.period,
        thread_id=args.thread_id,
        demo_mode=True if args.demo else None,
        settings=settings,
    )
    report = state["final_report"]
    print(f"Thread ID : {report['thread_id']}")
    print(f"Provider  : {report['provider_used']}")
    print(f"Score     : {report['verdict']['score']}/10 (passed={report['verdict']['passed']}, revisions={report['revision_count']})")
    print(f"Charts    : {report['chart_paths']}")
    print("\nTrace:")
    for line in state.get("trace_log", []):
        print(f"  - {line}")
    if state.get("errors"):
        print("\nWarnings / Errors:")
        for err in state["errors"]:
            print(f"  ! {err}")


if __name__ == "__main__":
    main()
