# Multi-Agent Financial Market Research Assistant (`LangGraph`)

Production-oriented **LangGraph `StateGraph`** system that researches public equities in parallel (`NVDA`, `MSFT`, `AAPL`, `AMD`, etc.), computes deterministic quantitative metrics and Matplotlib charts, drafts a cited Markdown research report, enforces grounding through a bounded **reflection/review loop**, and persists full execution state in **SQLite**.

> **Scope note:** This analyzes **public stock equities** via `yfinance` — not real estate. Reports are for informational and educational research purposes only and do **not** constitute financial or investment advice.

## Key Engineering Highlights

1. **Parallel Fan-Out & Resettable Reducers (`Send` API):** `planner` resolves company names (e.g., `Apple -> AAPL`), injects today's date so web queries target current news, and dynamically dispatches concurrent `fetch_ticker[*]` and `search_web[*]` workers via LangGraph's `Send` API. Results merge safely through a custom `_merge_or_reset` reducer with a `reset_list()` sentinel — preventing old runs from leaking when reusing a `thread_id`.
2. **Deterministic Quantitative Integrity & Thread-Safe Charts:** Return, annualized volatility (`sqrt(252)`), period high/low, `SMA-20`, and 3 PNG charts (`relative_performance.png`, `return_vs_volatility.png`, `<ticker>_price_sma20.png`) are computed strictly in Python using Matplotlib's OO API (`Figure` + `FigureCanvasAgg`) — never invented by the LLM and safe under FastAPI's threadpool. Non-finite/non-positive prices (`0`, `NaN`, `Inf`) are filtered out.
3. **Indirect Prompt-Injection Defense:** Untrusted web snippets pass through `sanitize_untrusted_text()` (loop-stripped nested HTML tags, zero-width Unicode, markdown tracking images, and injection patterns) and are wrapped in `<untrusted_web_data>` delimiters before reaching the Analyst or Writer.
4. **Grounded Reflection Loop (8 Deterministic Checks + LLM Rubric):** `reviewer` runs 8 mandatory Python checks that the LLM **cannot** override:
   - `has_market_data` — real price snapshots exist (short-circuits straight to `finalize` if all fetches fail)
   - `has_executive_summary` — contains `## Executive Summary`
   - `mentions_all_tickers` — every ticker matched via word-boundary regex (`(?<![A-Z0-9])...`)
   - `has_verified_citations` — every cited URL is an exact subset of retrieved `allowed_urls` (no hallucinated Yahoo/web URLs; Writer receives explicit `Allowed URLs` or `NONE`)
   - `references_charts` — references every generated PNG chart filename
   - `has_disclaimer` — includes the required research disclaimer
   - `min_length_ok` — draft length `>= 350` characters
   - `no_prompt_injection_leak` — rejects `<system>`, `[SYSTEM]`, `### SYSTEM:`, `javascript:`, and `data:`
   Failing drafts route back to `writer` with verbatim fix instructions, bounded by `max_revisions` (default `2`).
5. **Persistent State Checkpointing (`SqliteSaver`):** Every run is saved in SQLite (`data/checkpoints.db`, 30s busy timeout) keyed by a validated `thread_id` (`^[A-Za-z0-9_-]{1,48}$`), enabling checkpoint reload in both FastAPI (`GET /api/v1/runs/{thread_id}`) and Streamlit.
6. **Multi-Provider Routing & Zero-Key Demo Mode:** Supports `openrouter`, `openai`, `groq`, `gemini`, and `auto` fallback to offline `demo` mode. Uses `json.JSONDecoder().raw_decode()` and `content_to_text()` for provider compatibility, skipping retries on `401`/`403`/`429`/timeouts.
7. **Hardened Containers & Automated CI:** Non-root `appuser`, `HEALTHCHECK`, localhost-only port bindings (`127.0.0.1`), `USE_API=true` in Docker Compose (so `ui` talks to `api` over HTTP instead of sharing SQLite WAL across containers), dynamic `/charts/{thread_id}/{filename}` path-traversal checks, and **17 automated pytest tests** in GitHub Actions CI.

## Architecture Topology

```mermaid
flowchart TD
    START([START]) --> planner["planner (reset_list + date + ticker map)"]
    planner -->|"Send per ticker"| fetch_ticker["fetch_ticker[*] (yfinance + finite math)"]
    planner -->|"Send per query"| search_web["search_web[*] (Tavily / DDGS + sanitize)"]
    fetch_ticker --> analyst["analyst (<untrusted_web_data>)"]
    search_web --> analyst
    analyst --> chart["chart (3x Matplotlib OO PNGs)"]
    chart --> writer["writer (Allowed URLs grounding)"]
    writer --> reviewer["reviewer (8 deterministic checks + LLM rubric)"]
    reviewer -->|"failed & rev < max (has_market_data)"| writer
    reviewer -->|"passed / max / no data"| finalize["finalize (report.md / report.json)"]
    finalize --> END([END])
```

## Project Layout

| Path | Responsibility |
| :--- | :--- |
| `market_research/config.py` | Pydantic `Settings` loading env vars (`auto`, `demo`, `openrouter`, `openai`, `groq`, `gemini`) with zero hardcoded secrets. |
| `market_research/schemas.py` | 7 Pydantic v2 contracts (`ResearchPlan`, `MarketSnapshot`, `SearchFinding`, `FinancialAnalysis`, `LLMRubricVerdict`, `ReviewVerdict`, `FinalReport`). |
| `market_research/state.py` | `ResearchState` with custom `_merge_or_reset` reducer + `reset_list()` sentinel and `Send` worker states. |
| `market_research/llm.py` | Multi-provider chat model factory, `content_to_text()`, `raw_decode()` JSON extraction, and smart retry guards. |
| `market_research/tools.py` | Ticker/thread-id validators, `sanitize_untrusted_text()`, `safe_url()`, `yfinance` metrics, Tavily/DDGS search, and OO Matplotlib charts. |
| `market_research/nodes.py` | All 8 graph nodes (`planner`, `fetch_ticker`, `search_web`, `analyst`, `chart`, `writer`, `reviewer`, `finalize`). |
| `market_research/graph.py` | `StateGraph` assembly, `_UNSET` sentinel for `llm=None`, `Send` dispatcher, `route_after_review`, `SqliteSaver`, and Mermaid export. |
| `market_research/cli.py` | CLI runner saving `report.md`, `report.json`, and PNG charts under `outputs/<thread_id>/`. |
| `api.py` | FastAPI backend (`/health`, `/api/v1/research`, `/api/v1/runs/{thread_id}`, `/api/v1/graph/mermaid`, `/charts/{thread_id}/{filename}`). |
| `app.py` | Streamlit dashboard (KPI cards, Executive Report, Charts, QA Checks & Trace, Mermaid Topology, checkpoint reload). |
| `tests/` | **17 deterministic pytest tests** covering schemas, sanitizers, ticker mapping, math, thread-safe charts, `Send` fan-out, reflection loop, SQLite persistence, and FastAPI. |
| `.env.example` | Clean environment variable template (zero API keys). |
| `Dockerfile` / `docker-compose.yml` | Hardened non-root multi-service setup with HTTP-isolated UI→API communication. |

## Quickstart (Local `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
copy .env.example .env        # Optional: add an LLM key and/or TAVILY_API_KEY
```

### Run Offline Demo (Zero API Keys)

```powershell
python -m market_research.cli --query "Compare Apple, Microsoft, and AMD" --demo
```

### Run Streamlit Dashboard

```powershell
streamlit run app.py
```

Open `http://127.0.0.1:8501`. Leave the sidebar **Tickers** field empty to auto-detect companies from your research question, or enter comma-separated symbols (e.g., `AAPL, MSFT, NVDA`) to override explicitly.

### Run FastAPI Backend (Optional Standalone)

```powershell
uvicorn api:app --reload --port 8000
```

## Quickstart (Docker Compose)

```powershell
docker compose up --build -d
```

- FastAPI: `http://127.0.0.1:8000/health`
- Streamlit UI: `http://127.0.0.1:8501`

> **Tip (Windows / WSL2):** Once images are built locally, start with `docker compose up -d --no-build` when code hasn't changed. If BuildKit or DuckDuckGo hits intermittent DNS failures (`no such host` / `Server Failure`), add `"dns": ["8.8.8.8", "1.1.1.1"]` in **Docker Desktop → Settings → Docker Engine** and restart.

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, resolved LLM provider, and checkpoint DB filename. |
| `POST` | `/api/v1/research` | Executes the graph for `{query, tickers, period, thread_id?, demo_mode?}` and returns `report`, `chart_urls`, `trace_log`, and `errors`. |
| `GET` | `/api/v1/runs/{thread_id}` | Loads persisted checkpoint state from SQLite. |
| `GET` | `/api/v1/graph/mermaid` | Returns live Mermaid diagram source of the compiled `StateGraph`. |
| `GET` | `/charts/{thread_id}/{filename}` | Serves generated PNG charts safely with thread-id and path-traversal validation. |

## Testing & Graph Inspection

```powershell
pytest -v
python -m market_research.cli --mermaid
```

## Known Trade-Offs & Production Upgrades

- **Sync execution in FastAPI:** `POST /api/v1/research` runs synchronously per request; high-concurrency deployments should offload runs to a background queue (Celery/ARQ) with SSE progress streaming (`graph.stream()`).
- **SQLite checkpointer:** `SqliteSaver` is ideal for single-node deployments (Docker Compose uses `USE_API=true` so only `api` writes SQLite); horizontal scaling should swap in `PostgresSaver`.
- **Web search fallback:** Without `TAVILY_API_KEY`, `ddgs` falls back across public engines (Brave/DuckDuckGo/Yahoo/Wikipedia/Startpage), which can hit rate limits (`429`) or DNS blips; configuring `TAVILY_API_KEY` gives cleaner, more consistent citations.
- **No `interrupt_before` by default:** This system is read-only/analytical with no side effects (no trading or external emails); if extended to execute actions, enable `interrupt_before=["finalize"]` using the existing checkpointer.
