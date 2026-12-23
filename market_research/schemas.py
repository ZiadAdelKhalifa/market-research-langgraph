"""Strict Pydantic v2 schemas shared across LangGraph nodes, API, and UI."""

from typing import Literal

from pydantic import BaseModel, Field


class ResearchPlan(BaseModel):
    """Structured plan produced by the Planner node."""

    topic: str = Field(..., min_length=3, max_length=300)
    tickers: list[str] = Field(default_factory=list, max_length=5)
    search_queries: list[str] = Field(default_factory=list, max_length=5)
    sub_questions: list[str] = Field(default_factory=list, max_length=5)
    period: Literal["1mo", "3mo", "6mo", "1y"] = "3mo"


class PricePoint(BaseModel):
    date: str
    close: float


class MarketSnapshot(BaseModel):
    """Quantitative metrics computed deterministically from OHLCV series."""

    ticker: str
    name: str
    sector: str = "Unknown"
    currency: str = "USD"
    current_price: float
    period: str
    period_return_pct: float
    annualized_volatility_pct: float
    period_high: float
    period_low: float
    sma_20: float | None = None
    market_cap: float | None = None
    pe_ratio: float | None = None
    history: list[PricePoint] = Field(default_factory=list)
    data_source: Literal["yfinance", "synthetic_demo"] = "yfinance"


class SearchFinding(BaseModel):
    """Sanitized web search item passed into Analyst and Writer nodes."""

    query: str
    title: str
    url: str
    snippet: str
    source: Literal["tavily", "ddgs", "demo"] = "ddgs"


class TickerAssessment(BaseModel):
    ticker: str
    stance: Literal["bullish", "neutral", "bearish"]
    rationale: str


class FinancialAnalysis(BaseModel):
    """Structured synthesis of numeric snapshots and sanitized news findings."""

    summary: str
    key_metrics: list[str] = Field(default_factory=list)
    ticker_assessments: list[TickerAssessment] = Field(default_factory=list)
    catalysts: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    risk_rating: Literal["low", "medium", "high"] = "medium"


class LLMRubricVerdict(BaseModel):
    """Rubric verdict requested from the Reviewer LLM (deterministic checks stay in Python)."""

    passed: bool
    score: int = Field(..., ge=1, le=10)
    issues: list[str] = Field(default_factory=list)
    revision_instructions: str = ""


class ReviewVerdict(BaseModel):
    """Combined quality gate verdict (deterministic Python checks + optional LLM rubric)."""

    passed: bool
    score: int = Field(..., ge=1, le=10)
    deterministic_checks: dict[str, bool] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    revision_instructions: str = ""


class FinalReport(BaseModel):
    """Final deliverable persisted in checkpoints, outputs/, API, and UI."""

    thread_id: str
    title: str
    executive_summary: str
    markdown_body: str
    chart_paths: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    verdict: ReviewVerdict
    revision_count: int = 0
    provider_used: str = "demo"
    disclaimer: str = (
        "This report is generated for informational and educational research purposes only "
        "and does not constitute financial or investment advice."
    )
