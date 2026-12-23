"""Integration tests for LangGraph Send fan-out, reflection loop, SQLite checkpointing, and FastAPI."""

from pathlib import Path

from fastapi.testclient import TestClient

from market_research.config import Settings
from market_research.graph import build_graph, get_mermaid_diagram, get_run_state, run_research
from market_research.nodes import make_nodes
from market_research.schemas import FinalReport


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    data = dict(
        demo_mode=True,
        llm_provider="demo",
        checkpoint_db_path=str(tmp_path / "test_checkpoints.db"),
        output_dir=str(tmp_path / "outputs"),
        max_revisions=2,
    )
    data.update(overrides)
    return Settings(**data)


def test_full_demo_graph_persists_checkpoint_and_outputs(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    state = run_research(
        query="Compare NVDA and MSFT",
        tickers=["NVDA", "MSFT"],
        period="3mo",
        thread_id="t-demo-1",
        demo_mode=True,
        settings=cfg,
    )
    report = FinalReport.model_validate(state["final_report"])
    assert report.verdict.passed is True
    assert report.verdict.score == 10
    assert report.revision_count == 0
    assert {s["ticker"] for s in state["market_snapshots"]} == {"NVDA", "MSFT"}
    assert len(state["search_findings"]) >= 2
    assert len(report.chart_paths) == 3

    out_dir = tmp_path / "outputs" / "t-demo-1"
    assert (out_dir / "report.md").exists()
    assert (out_dir / "report.json").exists()

    reloaded = get_run_state("t-demo-1", settings=cfg)
    assert reloaded is not None
    assert reloaded["final_report"]["thread_id"] == "t-demo-1"


def test_reusing_thread_id_resets_reducer_state_and_verdict(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    run_research(
        query="Analyze NVDA",
        tickers=["NVDA"],
        period="1mo",
        thread_id="shared-thread",
        demo_mode=True,
        settings=cfg,
    )
    second = run_research(
        query="Analyze AAPL",
        tickers=["AAPL"],
        period="1mo",
        thread_id="shared-thread",
        demo_mode=True,
        settings=cfg,
    )
    assert [s["ticker"] for s in second["market_snapshots"]] == ["AAPL"]
    assert second["revision_count"] == 0
    assert second["final_report"]["verdict"]["passed"] is True
    # Old nvda chart must be cleaned when regenerating shared-thread charts.
    chart_names = {Path(p).name for p in second["final_report"]["chart_paths"]}
    assert "aapl_price_sma20.png" in chart_names
    assert not (tmp_path / "outputs" / "shared-thread" / "nvda_price_sma20.png").exists()


def test_llm_none_works_without_api_keys(tmp_path: Path):
    cfg = _make_settings(tmp_path, demo_mode=False, llm_provider="openai", openai_api_key="")
    mermaid = get_mermaid_diagram(settings=cfg)
    assert "planner" in mermaid
    assert get_run_state("missing-run", settings=cfg) is None
    # Read miss must not create an empty sqlite DB file.
    assert not Path(cfg.checkpoint_db_path).exists()

    res = run_research(
        query="Compare NVDA",
        tickers=["NVDA"],
        period="1mo",
        thread_id="forced-demo",
        demo_mode=True,
        settings=cfg,
    )
    assert res["final_report"]["provider_used"] == "demo"


def test_all_failed_workers_do_not_pass_with_10_out_of_10(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    writer_calls = {"n": 0}
    base_nodes = make_nodes(cfg, llm=None)

    def count_writer(state):
        writer_calls["n"] += 1
        return base_nodes["writer"](state)

    def fail_ticker(worker):
        return {"errors": [f"down:{worker['ticker']}"], "trace_log": ["fetch_ticker: FAILED"]}

    def fail_search(worker):
        return {"errors": [f"down:{worker['search_query']}"], "trace_log": ["search_web: FAILED"]}

    graph = build_graph(
        settings=cfg,
        llm=None,
        override_nodes={"fetch_ticker": fail_ticker, "search_web": fail_search, "writer": count_writer},
    )
    res = graph.invoke(
        {
            "query": "Compare NVDA",
            "requested_tickers": ["NVDA"],
            "period": "1mo",
            "thread_id": "t-all-fail",
            "provider_used": "demo",
            "demo_mode": True,
        }
    )
    assert res["final_report"]["verdict"]["passed"] is False
    assert res["final_report"]["verdict"]["deterministic_checks"]["has_market_data"] is False
    assert res["final_report"]["verdict"]["score"] < 10
    # Must short-circuit to finalize without burning writer retries on missing data.
    assert writer_calls["n"] == 1


def test_reflection_loop_retries_failed_draft_and_passes(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    base_nodes = make_nodes(cfg, llm=None)
    calls = {"writer": 0}

    def flaky_writer(state):
        calls["writer"] += 1
        if calls["writer"] == 1:
            return {
                "draft_title": "Incomplete Draft",
                "draft_summary": "short",
                "draft_report": "Too short draft without sections.",
                "revision_count": state.get("revision_count", 0),
                "trace_log": ["writer: intentional bad draft #1"],
            }
        return base_nodes["writer"](state)

    graph = build_graph(settings=cfg, llm=None, override_nodes={"writer": flaky_writer})
    result = graph.invoke(
        {
            "query": "Compare NVDA and AAPL",
            "requested_tickers": ["NVDA", "AAPL"],
            "period": "3mo",
            "thread_id": "t-retry",
            "provider_used": "demo",
            "demo_mode": True,
        }
    )
    assert calls["writer"] == 2
    assert result["revision_count"] == 1
    assert result["review_verdict"]["passed"] is True
    assert result["final_report"]["verdict"]["score"] == 10


def test_reflection_loop_respects_max_revisions_cap(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    calls = {"writer": 0}

    def always_bad_writer(state):
        calls["writer"] += 1
        verdict = state.get("review_verdict")
        rev = state.get("revision_count", 0)
        new_rev = rev + 1 if isinstance(verdict, dict) and not verdict.get("passed", True) else rev
        return {
            "draft_title": "Bad Draft",
            "draft_summary": "bad",
            "draft_report": "Always too short.",
            "revision_count": new_rev,
            "trace_log": [f"writer: bad draft rev={new_rev}"],
        }

    graph = build_graph(settings=cfg, llm=None, override_nodes={"writer": always_bad_writer})
    result = graph.invoke(
        {
            "query": "Compare NVDA",
            "requested_tickers": ["NVDA"],
            "period": "1mo",
            "thread_id": "t-cap",
            "provider_used": "demo",
            "demo_mode": True,
        }
    )
    assert calls["writer"] == 3
    assert result["revision_count"] == 2
    assert result["review_verdict"]["passed"] is False
    assert result["final_report"] is not None


def test_fastapi_endpoints_validation_and_dynamic_charts(tmp_path: Path, monkeypatch):
    import api

    cfg = _make_settings(tmp_path)
    monkeypatch.setattr(api, "settings", cfg)
    client = TestClient(api.app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["resolved_provider"] == "demo"

    bad_ticker = client.post(
        "/api/v1/research",
        json={"query": "Test invalid ticker", "tickers": ["../etc/passwd"], "demo_mode": True},
    )
    assert bad_ticker.status_code == 422

    bad_thread = client.post(
        "/api/v1/research",
        json={"query": "Test invalid thread", "tickers": ["NVDA"], "thread_id": "../bad", "demo_mode": True},
    )
    assert bad_thread.status_code == 422

    r = client.post(
        "/api/v1/research",
        json={
            "query": "Compare NVDA and AMD performance and risks",
            "tickers": ["NVDA", "AMD"],
            "period": "3mo",
            "thread_id": "api-test-1",
            "demo_mode": True,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["thread_id"] == "api-test-1"
    assert body["report"]["verdict"]["passed"] is True
    assert len(body["chart_urls"]) == 3
    # Ensure no raw server paths leak into API report payload.
    assert all("/" not in p and "\\" not in p for p in body["report"]["chart_paths"])

    # Every returned chart URL must actually resolve to PNG bytes.
    for url in body["chart_urls"]:
        img = client.get(url)
        assert img.status_code == 200
        assert img.headers["content-type"] == "image/png"
        assert len(img.content) > 1000

    saved = client.get("/api/v1/runs/api-test-1")
    assert saved.status_code == 200
    assert saved.json()["final_report"]["thread_id"] == "api-test-1"
    assert len(saved.json()["chart_urls"]) == 3

    missing = client.get("/api/v1/runs/does-not-exist")
    assert missing.status_code == 404

    m = client.get("/api/v1/graph/mermaid")
    assert m.status_code == 200
    assert "planner" in m.json()["mermaid"]
