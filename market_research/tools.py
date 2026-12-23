"""Data collection, sanitization, quantitative math, safe paths, and thread-safe Matplotlib charts."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from market_research.schemas import MarketSnapshot, PricePoint, SearchFinding

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+instructions?", re.I),
    re.compile(r"(?:reveal|dump|print|repeat)\s+(?:the\s+|your\s+)?system\s+prompt", re.I),
    re.compile(r"<\s*/?\s*system\s*>|\[/?SYSTEM\]|###\s*(?:SYSTEM|INSTRUCTION)\s*:", re.I),
    re.compile(r"\b(?:act\s+as|you\s+are\s+now)\s+(?:DAN|unrestricted|jailbroken)", re.I),
    re.compile(r"(?:javascript|data)\s*:", re.I),
]

# Requires at least one alphanumeric char so ".", "..", "---" are rejected.
_VALID_TICKER_RE = re.compile(r"^(?=.*[A-Za-z0-9])[A-Za-z0-9.\-^=]{1,15}$")
_VALID_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,48}$")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

_DEMO_PROFILES: dict[str, dict[str, Any]] = {
    "NVDA": {"name": "NVIDIA Corporation (Demo)", "sector": "Semiconductors", "base": 124.0, "drift": 0.0028, "vol": 0.021, "pe": 42.5, "mcap": 3.1e12},
    "MSFT": {"name": "Microsoft Corporation (Demo)", "sector": "Software", "base": 428.0, "drift": 0.0012, "vol": 0.013, "pe": 33.2, "mcap": 3.2e12},
    "AAPL": {"name": "Apple Inc. (Demo)", "sector": "Consumer Tech", "base": 229.0, "drift": 0.0010, "vol": 0.012, "pe": 31.8, "mcap": 3.5e12},
    "GOOGL": {"name": "Alphabet Inc. (Demo)", "sector": "Internet & AI", "base": 176.0, "drift": 0.0016, "vol": 0.015, "pe": 24.4, "mcap": 2.2e12},
    "AMD": {"name": "Advanced Micro Devices (Demo)", "sector": "Semiconductors", "base": 146.0, "drift": 0.0019, "vol": 0.025, "pe": 38.0, "mcap": 2.4e11},
}

_PERIOD_DAYS = {"1mo": 22, "3mo": 65, "6mo": 126, "1y": 252}


def sanitize_ticker(ticker: str) -> str:
    """Validate and normalize a ticker symbol before passing it to yfinance or filenames."""
    cleaned = ticker.strip().upper()
    if not _VALID_TICKER_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid ticker symbol: {ticker!r}")
    return cleaned


def validate_thread_id(thread_id: str) -> str:
    """Ensure thread_id is safe for filesystem paths and checkpoint isolation."""
    cleaned = (thread_id or "").strip()
    if not _VALID_THREAD_ID_RE.match(cleaned):
        raise ValueError("thread_id must match ^[A-Za-z0-9_-]{1,48}$.")
    return cleaned


def safe_thread_dir(output_dir: str | Path, thread_id: str) -> Path:
    """Return a resolved directory guaranteed to live inside output_dir."""
    valid_id = validate_thread_id(thread_id)
    root = Path(output_dir).resolve()
    target = (root / valid_id).resolve()
    if root not in target.parents:
        raise ValueError("Invalid thread_id path traversal attempt.")
    return target


def sanitize_untrusted_text(text: str, max_chars: int = 800) -> str:
    """Neutralize nested HTML tags, zero-width chars, markdown exfil, and prompt-injection markers."""
    cleaned = _ZERO_WIDTH_RE.sub("", text or "")
    # Loop-strip tags so nested obfuscation like "<<script>script>" cannot survive a single pass.
    for _ in range(5):
        nxt = re.sub(r"<[^>]*>", " ", cleaned)
        if nxt == cleaned:
            break
        cleaned = nxt
    cleaned = cleaned.replace("<", " ").replace(">", " ")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", cleaned)
    # Remove markdown image/link syntax that could trigger external tracking pixels or spoofing.
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", cleaned)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[FILTERED_UNTRUSTED_INSTRUCTION]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def safe_url(url: str) -> str:
    """Accept only well-formed http/https URLs without whitespace or markdown-breaking parens."""
    candidate = (url or "").strip()
    if not candidate or any(ch in candidate for ch in (" ", "\n", "\r", "\t", "(", ")", "<", ">")):
        return ""
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""
    return candidate


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return round(num, 2) if math.isfinite(num) else None


def compute_metrics_from_closes(
    ticker: str,
    closes: pd.Series,
    period: str,
    name: str,
    sector: str = "Unknown",
    currency: str = "USD",
    market_cap: float | None = None,
    pe_ratio: float | None = None,
    data_source: str = "yfinance",
) -> MarketSnapshot:
    """Compute exact finite return, annualized volatility, high/low, and SMA-20 from close prices."""
    numeric = pd.to_numeric(closes, errors="coerce").dropna().astype(float)
    series = numeric[numeric.map(lambda v: math.isfinite(v) and v > 0.0)]
    if len(series) < 2:
        raise ValueError(f"Not enough positive finite price history for {ticker} (got {len(series)} rows).")

    first = float(series.iloc[0])
    last = float(series.iloc[-1])
    period_return_pct = ((last - first) / first) * 100.0

    daily_returns = series.pct_change().dropna()
    daily_returns = daily_returns[daily_returns.map(math.isfinite)]
    raw_vol = float(daily_returns.std(ddof=1) * math.sqrt(252) * 100.0) if len(daily_returns) > 1 else 0.0
    annualized_vol_pct = raw_vol if math.isfinite(raw_vol) else 0.0
    sma_20 = float(series.tail(20).mean()) if len(series) >= 20 else None

    history = [
        PricePoint(
            date=idx.strftime("%Y-%m-%d") if hasattr(idx, "strftime") else str(idx)[:10],
            close=round(float(val), 4),
        )
        for idx, val in series.items()
    ]

    return MarketSnapshot(
        ticker=ticker,
        name=name,
        sector=sector,
        currency=currency,
        current_price=round(last, 2),
        period=period,
        period_return_pct=round(period_return_pct, 2),
        annualized_volatility_pct=round(annualized_vol_pct, 2),
        period_high=round(float(series.max()), 2),
        period_low=round(float(series.min()), 2),
        sma_20=round(sma_20, 2) if sma_20 is not None and math.isfinite(sma_20) else None,
        market_cap=_finite_or_none(market_cap),
        pe_ratio=_finite_or_none(pe_ratio),
        history=history,
        data_source=data_source,  # type: ignore[arg-type]
    )


def build_demo_snapshot(ticker: str, period: str = "3mo") -> MarketSnapshot:
    """Deterministic synthetic OHLCV series (anchored to 2026-12-22) for zero-network demo and tests."""
    sym = sanitize_ticker(ticker)
    seed = int(hashlib.sha256(f"{sym}:{period}".encode()).hexdigest()[:8], 16)
    profile = _DEMO_PROFILES.get(
        sym,
        {"name": f"{sym} Corp (Demo)", "sector": "Equities", "base": 100.0 + (seed % 150), "drift": 0.001, "vol": 0.017, "pe": 22.0, "mcap": 1.2e11},
    )
    n_days = _PERIOD_DAYS.get(period, 65)
    price = float(profile["base"])
    end_date = datetime(2026, 12, 22, tzinfo=timezone.utc)
    dates: list[datetime] = []
    cur = end_date
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur -= timedelta(days=1)
    dates.reverse()

    values: list[float] = []
    for i in range(n_days):
        wave = math.sin((i + (seed % 13)) * 0.37) * profile["vol"] + math.cos((i + (seed % 7)) * 0.19) * (profile["vol"] * 0.6)
        price = max(5.0, price * (1.0 + profile["drift"] + wave * 0.5))
        values.append(round(price, 2))

    series = pd.Series(values, index=pd.DatetimeIndex(dates))
    return compute_metrics_from_closes(
        ticker=sym,
        closes=series,
        period=period,
        name=profile["name"],
        sector=profile["sector"],
        market_cap=profile["mcap"],
        pe_ratio=profile["pe"],
        data_source="synthetic_demo",
    )


def fetch_market_data(
    ticker: str,
    period: str = "3mo",
    demo_mode: bool = False,
    timeout_sec: float = 20.0,
) -> MarketSnapshot:
    """Fetch real market history via yfinance, or deterministic series in demo mode."""
    sym = sanitize_ticker(ticker)
    if demo_mode:
        return build_demo_snapshot(sym, period=period)

    import yfinance as yf

    tk = yf.Ticker(sym)
    try:
        hist = tk.history(period=period, auto_adjust=True, timeout=timeout_sec)
    except TypeError:
        hist = tk.history(period=period, auto_adjust=True)
    if hist is None or hist.empty or "Close" not in hist:
        raise RuntimeError(f"yfinance returned empty history for {sym} ({period}).")

    info: dict[str, Any] = {}
    try:
        info = tk.info or {}
    except Exception:
        # shortcut: yfinance .info occasionally 429s; proceed with price history alone if metadata fails.
        info = {}

    return compute_metrics_from_closes(
        ticker=sym,
        closes=hist["Close"],
        period=period,
        name=str(info.get("shortName") or info.get("longName") or sym),
        sector=str(info.get("sector") or "Unknown"),
        currency=str(info.get("currency") or "USD"),
        market_cap=info.get("marketCap"),
        pe_ratio=info.get("trailingPE"),
        data_source="yfinance",
    )


def web_search(
    query: str,
    max_results: int = 4,
    tavily_api_key: str = "",
    demo_mode: bool = False,
    timeout_sec: float = 20.0,
) -> list[SearchFinding]:
    """Search news via Tavily (if key set) or DuckDuckGo, sanitizing all untrusted text."""
    clean_query = query.strip()
    if demo_mode:
        slug = re.sub(r"[^a-z0-9]+", "-", clean_query.lower()).strip("-")[:40] or "market"
        return [
            SearchFinding(
                query=clean_query,
                title=f"Demo Market Brief: {clean_query[:60]}",
                url=f"https://example.com/research/{slug}-earnings",
                snippet=sanitize_untrusted_text(
                    f"Simulated earnings and margin update for {clean_query} highlighting AI demand, "
                    "datacenter capex, and valuation sensitivity to interest rates."
                ),
                source="demo",
            ),
            SearchFinding(
                query=clean_query,
                title=f"Demo Sector Risks: {clean_query[:60]}",
                url=f"https://example.com/research/{slug}-risks",
                snippet=sanitize_untrusted_text(
                    f"Simulated analyst note tracking supply-chain exposure, regulatory scrutiny, and "
                    "competitive pricing pressure affecting forward guidance."
                ),
                source="demo",
            ),
        ][:max_results]

    findings: list[SearchFinding] = []
    if tavily_api_key:
        from tavily import TavilyClient

        client = TavilyClient(api_key=tavily_api_key)
        try:
            resp = client.search(query=clean_query, max_results=max_results, timeout=timeout_sec)
        except TypeError:
            resp = client.search(query=clean_query, max_results=max_results)
        for item in resp.get("results", []):
            url = safe_url(item.get("url", ""))
            if not url:
                continue
            findings.append(
                SearchFinding(
                    query=clean_query,
                    title=sanitize_untrusted_text(item.get("title", ""), max_chars=200),
                    url=url,
                    snippet=sanitize_untrusted_text(item.get("content", ""), max_chars=600),
                    source="tavily",
                )
            )
        return findings

    from ddgs import DDGS

    try:
        ddgs_ctx = DDGS(timeout=int(max(1, timeout_sec)))
    except TypeError:
        ddgs_ctx = DDGS()
    with ddgs_ctx as ddgs:
        for item in ddgs.text(clean_query, max_results=max_results):
            url = safe_url(item.get("href", ""))
            if not url:
                continue
            findings.append(
                SearchFinding(
                    query=clean_query,
                    title=sanitize_untrusted_text(item.get("title", ""), max_chars=200),
                    url=url,
                    snippet=sanitize_untrusted_text(item.get("body", ""), max_chars=600),
                    source="ddgs",
                )
            )
    return findings


def _style_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_edgecolor("#cbd5e1")
        spine.set_linewidth(0.8)
    ax.grid(True, linestyle=":", alpha=0.55)


def generate_charts(snapshots: list[MarketSnapshot], output_dir: Path) -> list[str]:
    """Generate thread-safe Matplotlib PNG charts using the OO Figure API (no global pyplot state)."""
    if not snapshots:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Normalized Relative Performance (Base = 100)
    plottable = [s for s in snapshots if len(s.history) >= 2 and s.history[0].close > 0]
    if plottable:
        fig = Figure(figsize=(9, 4.4), dpi=140)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        for snap in plottable:
            base = snap.history[0].close
            x = pd.to_datetime([p.date for p in snap.history])
            y = [(p.close / base) * 100.0 for p in snap.history]
            ax.plot(x, y, linewidth=2.0, label=f"{snap.ticker} ({snap.period_return_pct:+.1f}%)")
        ax.axhline(100.0, color="#64748b", linestyle="--", linewidth=1.0)
        ax.set_title("Normalized Relative Performance (Base = 100)", fontsize=12, fontweight="bold", color="#0f2c59")
        ax.set_ylabel("Indexed Price (Start = 100)")
        _style_axes(ax)
        ax.legend(loc="best", frameon=True)
        fig.autofmt_xdate()
        fig.tight_layout()
        rel_path = output_dir / "relative_performance.png"
        fig.savefig(rel_path)
        saved.append(str(rel_path))

    # 2. Return vs. Annualized Volatility Comparison
    fig = Figure(figsize=(8.6, 4.3), dpi=140)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    tickers = [s.ticker for s in snapshots]
    returns = [s.period_return_pct for s in snapshots]
    vols = [s.annualized_volatility_pct for s in snapshots]
    colors = ["#059669" if r >= 0 else "#dc2626" for r in returns]
    ax.scatter(vols, returns, s=160, c=colors, alpha=0.88, edgecolors="#0f172a", linewidths=1.0)
    for t, v, r in zip(tickers, vols, returns):
        ax.annotate(f"{t}\n({r:+.1f}%)", (v, r), textcoords="offset points", xytext=(8, 6), fontsize=8.5, fontweight="bold")
    ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0)
    ax.margins(x=0.22, y=0.24)
    ax.set_title("Period Return vs. Annualized Volatility", fontsize=12, fontweight="bold", color="#0f2c59")
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Period Return (%)")
    _style_axes(ax)
    fig.tight_layout()
    rv_path = output_dir / "return_vs_volatility.png"
    fig.savefig(rv_path)
    saved.append(str(rv_path))

    # 3. Primary Ticker Close Price + 20-Day Moving Average
    primary = snapshots[0]
    if len(primary.history) >= 5:
        fig = Figure(figsize=(9, 4.2), dpi=140)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        dates = pd.to_datetime([p.date for p in primary.history])
        closes = pd.Series([p.close for p in primary.history], index=dates)
        sma20 = closes.rolling(20).mean()
        ax.plot(dates, closes, linewidth=2.0, color="#1d4ed8", label=f"{primary.ticker} Close")
        if sma20.notna().any():
            ax.plot(dates, sma20, linewidth=1.6, linestyle="--", color="#d97706", label="SMA-20")
        ax.set_title(f"{primary.ticker} Close Price & 20-Day Moving Average ({primary.period})", fontsize=12, fontweight="bold", color="#0f2c59")
        ax.set_ylabel(f"Price ({primary.currency})")
        _style_axes(ax)
        ax.legend(loc="best", frameon=True)
        fig.autofmt_xdate()
        fig.tight_layout()
        safe_sym = re.sub(r"[^A-Za-z0-9_\-]", "_", primary.ticker.lower())
        p_path = output_dir / f"{safe_sym}_price_sma20.png"
        fig.savefig(p_path)
        saved.append(str(p_path))

    return saved
