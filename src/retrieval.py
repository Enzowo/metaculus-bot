"""Strict time-cutoff retrieval router, evidence compression, and persistent caching.

Anti-leakage guarantees:
1. Accepts ONLY `SanitizedQuestion` (never reads `resolution`, `actual_resolve_time`,
   or `bot_aggregate_reference`).
2. Enforces strict historical cutoff: only items published strictly BEFORE
   `question.scheduled_close_time` are retained.
3. Any external connector that cannot reliably enforce historical time cutoffs
   (e.g., live resolution pages, live prediction markets, generic web search) is
   explicitly marked `unverified_time_cutoff` and disabled under `strict_no_leakage=True`.
4. Caches locked evidence bundles to `cache/evidence_bundles/<post_id>.json` so
   Stage 3 A/B experiments can compare prompting/modeling on the exact same evidence.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from src.config import AppConfig
from src.llm_client import LLMClientProtocol, extract_json_object
from src.sanitizer import assert_no_forbidden_fields
from src.schemas import (
    EvidenceBundle,
    EvidenceItem,
    RetrievalCategory,
    RetrievalMode,
    SanitizedQuestion,
    SourceStatus,
    StructuredFactSummary,
    TimeCutoffStatus,
    TokenUsage,
)

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s\)\]>\"'`]+", re.IGNORECASE)
_META_NOISE_DOMAINS = ("metaculus.com/faq", "metaculus.com/questions/")
_DEFAULT_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        "will", "the", "be", "in", "of", "on", "at", "to", "for", "by", "from", "with",
        "as", "is", "are", "was", "were", "a", "an", "and", "or", "not", "this", "that",
        "what", "how", "many", "much", "before", "after", "during", "between", "more",
        "than", "less", "least", "most", "any", "has", "have", "had", "does", "do",
        "did", "its", "their", "his", "her", "who", "which", "where", "when", "if",
        "over", "under", "above", "below", "end", "start", "next", "new", "year",
    }
)

# Live quantitative market ticker routing (yfinance / Yahoo Finance v8 fallback).
_YFINANCE_KEYWORD_RULES: list[tuple[tuple[str, ...], str, str]] = [
    (("s&p 500", "s&p500", "sp500", "spx"), "^GSPC", "S&P 500 Index"),
    (("nasdaq composite", "nasdaq 100", "nasdaq"), "^IXIC", "NASDAQ Composite"),
    (("dow jones", "djia"), "^DJI", "Dow Jones Industrial Average"),
    (("vix", "volatility index"), "^VIX", "CBOE Volatility Index (VIX)"),
    (("gold price", "gold futures", "xau"), "GC=F", "Gold Futures"),
    (("crude oil", "wti", "brent"), "CL=F", "WTI Crude Oil Futures"),
    (("natural gas", "henry hub"), "NG=F", "Natural Gas Futures"),
    (("10-year treasury", "10 year treasury", "treasury yield"), "^TNX", "US 10-Year Treasury Yield"),
    (("eur/usd", "eurusd", "euro to dollar"), "EURUSD=X", "EUR/USD Exchange Rate"),
    (("usd/jpy", "usdjpy", "yen"), "JPY=X", "USD/JPY Exchange Rate"),
    (("gbp/usd", "gbpusd", "british pound"), "GBPUSD=X", "GBP/USD Exchange Rate"),
    (("usd/cny", "usdcny", "renminbi", "yuan"), "CNY=X", "USD/CNY Exchange Rate"),
    (("boliviano", "usd/bob"), "BOB=X", "USD/BOB Exchange Rate"),
    (("nvidia",), "NVDA", "NVIDIA Corp."),
    (("apple inc", "apple stock", "aapl"), "AAPL", "Apple Inc."),
    (("microsoft", "msft"), "MSFT", "Microsoft Corp."),
    (("tesla", "tsla"), "TSLA", "Tesla Inc."),
    (("amazon", "amzn"), "AMZN", "Amazon.com Inc."),
    (("alphabet", "google stock", "googl"), "GOOGL", "Alphabet Inc."),
    (("meta platforms",), "META", "Meta Platforms Inc."),
]

_EXPLICIT_TICKER_RE = re.compile(
    r"(?:\b(?:NYSE|NASDAQ|AMEX|TICKER)\s*[:\-]\s*|\$)([A-Z]{1,5})\b"
)

_DERIBIT_ASSET_RULES: list[tuple[tuple[str, ...], str, str, str]] = [
    (("bitcoin", "btc"), "btc_usd", "BTC-PERPETUAL", "Bitcoin (BTC/USD)"),
    (("ethereum", "ether ", "eth"), "eth_usd", "ETH-PERPETUAL", "Ethereum (ETH/USD)"),
]


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor that drops script/style/nav clutter."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "iframe", "template"})

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = data.strip()
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        else:
            self.text_parts.append(cleaned)


def _keyword_matches(blob: str, kw: str) -> bool:
    """Match short alphanumeric keywords on word boundaries to avoid false positives like 'eth' in 'whether'."""
    k = kw.strip().lower()
    if not k:
        return False
    if re.fullmatch(r"[a-z0-9]+", k) and len(k) <= 5:
        return re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", blob) is not None
    return k in blob


def _extract_clean_text_from_html(html_text: str, max_chars: int = 3500) -> tuple[str, str]:
    parser = _HTMLTextExtractor()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        plain = re.sub(r"<[^>]+>", " ", html_text)
        return "", re.sub(r"\s+", " ", plain).strip()[:max_chars]
    title = re.sub(r"\s+", " ", " ".join(parser.title_parts)).strip()[:200]
    body = re.sub(r"\s+", " ", " ".join(parser.text_parts)).strip()[:max_chars]
    return title, body


def _is_metaculus_url(url: str) -> bool:
    try:
        host = urlsplit(url).netloc.lower()
    except Exception:
        return True
    return "metaculus.com" in host


def _extract_search_tokens(text: str) -> list[str]:
    raw_tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-\.']*", text.lower())
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        clean = tok.strip(".'-")
        if len(clean) < 2 or clean in _STOPWORDS:
            continue
        if clean.isdigit() and len(clean) == 4 and clean.startswith("20"):
            # Keep year only if needed later; prioritize entity/topic words first.
            continue
        if clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _build_search_query(title: str, max_terms: int = 6) -> str:
    tokens = _extract_search_tokens(title)
    if not tokens:
        return title.strip()[:100]
    return " ".join(tokens[:max_terms])


def _lexical_relevance(question_title: str, candidate_title: str) -> tuple[float, int]:
    q_toks = set(_extract_search_tokens(question_title))
    c_toks = set(_extract_search_tokens(candidate_title))
    if not q_toks or not c_toks:
        return 0.0, 0
    inter = q_toks & c_toks
    union = q_toks | c_toks
    jaccard = len(inter) / max(len(union), 1)
    recall = len(inter) / max(len(q_toks), 1)
    score = 0.5 * jaccard + 0.5 * recall
    return score, len(inter)

# Keyword-based domain classifier (fast regex baseline, refined by cheap LLM).
_DOMAIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("ai_policy", ("openai", "anthropic", "caisi", "frontier model", "ai safety", "llm")),
    ("public_health", ("who ", "ebola", "outbreak", "virus", "cdc", "vaccine", "epidemic")),
    ("macroeconomics", ("nonfarm", "jobs", "payroll", "cpi", "inflation", "gdp", "unemployment", "bls", "fred")),
    ("finance_fx", ("exchange rate", "usd", "boliviano", "box office", "gross", "revenue", "price", "treasury", "stock")),
    ("energy_commodities", ("drilling rig", "baker hughes", "oil", "crude", "gasoline", "rig count", "nuclear")),
    ("us_politics", ("senate", "congress", "primary", "vote", "governor", "democrat", "republican", "pac", "donor", "randy fine", "soros")),
    ("legal_trials", ("trial", "testify", "murder", "court", "judge", "jury", "indictment", "verdict")),
    ("geopolitics", ("agreement", "treaty", "parliament", "election", "seats", "chamber of deputies", "israel", "tel aviv", "kazakh", "brazil", "argentina")),
]

# Publication lag guard (in days) for monthly/quarterly macro series in offline historical mode
# to prevent look-ahead leakage when observation date is 1st of month but release occurs the next month.
FRED_RELEASE_LAG_DAYS = 45

_MONTHLY_QUARTERLY_FRED_SERIES: frozenset[str] = frozenset(
    {
        "PAYEMS",
        "UNRATE",
        "CPIAUCSL",
        "GDP",
        "GDPC1",
        "PCEPI",
        "INDPRO",
        "RSAFS",
    }
)

# Public FRED series with exact historical observation dates and frequency tags.
_FRED_SERIES_RULES: list[tuple[tuple[str, ...], str, str, str]] = [
    (("nonfarm", "jobs", "economy add", "payroll", "bls"), "PAYEMS", "US Total Nonfarm Payrolls (Thousands of Persons, Monthly)", "monthly"),
    (("unemployment", "jobless"), "UNRATE", "US Unemployment Rate (%, Monthly)", "monthly"),
    (("cpi", "consumer price", "inflation"), "CPIAUCSL", "US Consumer Price Index for All Urban Consumers (Monthly)", "monthly"),
    (("10-year", "treasury", "yield"), "DGS10", "US 10-Year Treasury Constant Maturity Rate (Daily)", "daily"),
    (("crude oil", "wti"), "DCOILWTICO", "WTI Crude Oil Spot Price (Daily)", "daily"),
]


def compute_fred_effective_cutoff(
    cutoff_utc: datetime,
    frequency: str,
    *,
    strict_no_leakage: bool = True,
    release_lag_days: int = FRED_RELEASE_LAG_DAYS,
) -> datetime:
    """Compute effective observation-date cutoff for a FRED series.

    In strict offline historical mode, monthly/quarterly series require observation date
    strictly earlier than `scheduled_close_time - 45 days` to avoid next-month release leakage.
    """
    freq = (frequency or "").strip().lower()
    if strict_no_leakage and freq in ("monthly", "quarterly"):
        return cutoff_utc - timedelta(days=release_lag_days)
    return cutoff_utc - timedelta(days=1)


def _is_lagged_macro_item(item: EvidenceItem) -> bool:
    if item.category != "historical_finance_macro":
        return False
    freq = str(item.metadata.get("frequency") or "").strip().lower()
    if freq in ("monthly", "quarterly"):
        return True
    if freq == "daily":
        return False
    series_id = str(item.metadata.get("series_id") or "").strip().upper()
    if series_id in _MONTHLY_QUARTERLY_FRED_SERIES:
        return True
    title_low = item.title.lower()
    if "monthly" in title_low or "quarterly" in title_low:
        return True
    title_tokens = set(re.findall(r"[A-Z0-9_]+", item.title.upper()))
    return bool(title_tokens & _MONTHLY_QUARTERLY_FRED_SERIES)


def parse_utc_datetime(raw: Optional[str]) -> Optional[datetime]:
    """Parse ISO-8601 timestamp or YYYY-MM-DD date string into timezone-aware UTC datetime."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        normalized = text.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _clean_url(url: str) -> str:
    url = url.rstrip(".,;:!?")
    parts = urlsplit(url)
    # Remove noisy tracking query params like utm_*
    clean_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_")
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(clean_query), ""))


def extract_urls_from_question(question: SanitizedQuestion) -> tuple[list[str], list[str]]:
    """Return (official_resolution_urls, background_urls) via regex."""
    res_text = f"{question.resolution_criteria}\n{question.fine_print}"
    bg_text = question.description

    official: list[str] = []
    seen_off: set[str] = set()
    for raw in _URL_RE.findall(res_text):
        cleaned = _clean_url(raw)
        low = cleaned.lower()
        if any(noise in low for noise in _META_NOISE_DOMAINS):
            continue
        if cleaned not in seen_off:
            seen_off.add(cleaned)
            official.append(cleaned)

    background: list[str] = []
    seen_bg: set[str] = set(seen_off)
    for raw in _URL_RE.findall(bg_text):
        cleaned = _clean_url(raw)
        low = cleaned.lower()
        if any(noise in low for noise in _META_NOISE_DOMAINS):
            continue
        if cleaned not in seen_bg:
            seen_bg.add(cleaned)
            background.append(cleaned)

    return official, background


def classify_domain_regex(question: SanitizedQuestion) -> str:
    """Fast deterministic domain guess from question text."""
    blob = f"{question.title} {question.description} {question.resolution_criteria}".lower()
    for domain, keywords in _DOMAIN_RULES:
        if any(kw in blob for kw in keywords):
            return domain
    return "general"


def enforce_time_cutoff(
    items: list[EvidenceItem],
    cutoff_utc: Optional[datetime],
    *,
    strict_no_leakage: bool = True,
    macro_release_lag_days: int = FRED_RELEASE_LAG_DAYS,
) -> tuple[list[EvidenceItem], list[str]]:
    """Filter out any evidence item that violates historical time cutoff or release-lag rules."""
    kept: list[EvidenceItem] = []
    warnings: list[str] = []

    for item in items:
        if strict_no_leakage and (
            item.time_cutoff_status != "verified_time_cutoff" or not item.cutoff_verified
        ):
            warnings.append(
                f"Dropped unverified_time_cutoff item from {item.source_name}: {item.title[:80]}"
            )
            continue

        if cutoff_utc is not None:
            if item.published_at is None:
                if strict_no_leakage:
                    warnings.append(
                        f"Dropped undated item from {item.source_name} under strict_no_leakage."
                    )
                    continue
            else:
                pub_dt = parse_utc_datetime(item.published_at)
                if pub_dt is None:
                    if strict_no_leakage:
                        warnings.append(
                            f"Dropped item with unparseable published_at={item.published_at!r} from {item.source_name}."
                        )
                        continue
                else:
                    lagged = strict_no_leakage and _is_lagged_macro_item(item)
                    eff_cutoff = (
                        cutoff_utc - timedelta(days=macro_release_lag_days)
                        if lagged
                        else cutoff_utc
                    )
                    if pub_dt >= eff_cutoff:
                        lag_note = (
                            f" (release-lag {macro_release_lag_days}d applied to {cutoff_utc.isoformat()})"
                            if lagged
                            else ""
                        )
                        warnings.append(
                            f"Dropped post-cutoff item (published_at={item.published_at} >= "
                            f"effective_cutoff={eff_cutoff.isoformat()}{lag_note}) "
                            f"from {item.source_name}: {item.title[:80]}"
                        )
                        continue

        kept.append(item)

    return kept, warnings


@dataclass
class ConnectorOutput:
    status: SourceStatus
    items: list[EvidenceItem]


class RetrievalConnector(Protocol):
    name: str
    category: RetrievalCategory
    time_cutoff_status: TimeCutoffStatus

    async def fetch(
        self,
        question: SanitizedQuestion,
        *,
        domain: str,
        official_urls: list[str],
        cutoff_utc: Optional[datetime],
        strict_no_leakage: bool,
        offline_mode: bool = False,
        mode: RetrievalMode = "backtest",
    ) -> ConnectorOutput: ...


class OfficialResolutionPageConnector:
    """Fetches official resolution pages and Metaculus admin clarification comments in live mode.

    In `mode="backtest"` with `strict_no_leakage=True`, live scraping is disabled and marked
    `unverified_time_cutoff`. In `mode="live"`, scrapes extracted official resolution URLs
    (never Metaculus CP pages) and pulls staff/admin clarification comments if available.
    """

    name = "official_resolution_page"
    category: RetrievalCategory = "official_resolution_page"
    time_cutoff_status: TimeCutoffStatus = "unverified_time_cutoff"

    def __init__(
        self,
        *,
        metaculus_api_base: str = "https://www.metaculus.com/api",
        metaculus_token: str = "",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._metaculus_api_base = metaculus_api_base.rstrip("/")
        self._metaculus_token = metaculus_token.strip()
        self._http_client = http_client

    async def _fetch_official_url(
        self,
        client: httpx.AsyncClient,
        url: str,
        now_iso: str,
    ) -> tuple[Optional[EvidenceItem], Optional[str]]:
        if _is_metaculus_url(url):
            return None, f"Skipped Metaculus URL to prevent CP access: {url}"
        try:
            resp = await client.get(url, headers=_DEFAULT_HTTP_HEADERS, timeout=httpx.Timeout(8.0))
            if resp.status_code != 200:
                return None, f"URL {url[:60]} returned HTTP {resp.status_code}"
            content_type = (resp.headers.get("content-type") or "").lower()
            raw_text = resp.text[:150_000]
            if "json" in content_type:
                page_title = f"Official JSON Source ({urlsplit(url).netloc})"
                snippet = re.sub(r"\s+", " ", raw_text).strip()[:3000]
            elif "html" in content_type or "<html" in raw_text[:500].lower():
                page_title, snippet = _extract_clean_text_from_html(raw_text, max_chars=3000)
                page_title = page_title or f"Official Page ({urlsplit(url).netloc})"
            else:
                page_title = f"Official Source ({urlsplit(url).netloc})"
                snippet = re.sub(r"\s+", " ", raw_text).strip()[:3000]
            if len(snippet) < 30:
                return None, f"URL {url[:60]} yielded minimal readable text"
            return (
                EvidenceItem(
                    source_name=self.name,
                    category=self.category,
                    title=page_title,
                    url=url,
                    published_at=now_iso,
                    cutoff_verified=True,
                    time_cutoff_status="verified_time_cutoff",
                    snippet=snippet,
                    metadata={"source_kind": "official_resolution_url", "http_status": resp.status_code},
                ),
                None,
            )
        except Exception as exc:
            return None, f"URL {url[:60]} fetch error: {type(exc).__name__}"

    async def _fetch_admin_comments(
        self,
        client: httpx.AsyncClient,
        post_id: int,
        now_iso: str,
    ) -> tuple[Optional[EvidenceItem], Optional[str]]:
        if not post_id:
            return None, None
        url = f"{self._metaculus_api_base}/comments/"
        params = {
            "post": post_id,
            "is_private": "false",
            "author_is_staff": "true",
            "limit": 100,
        }
        headers = {"Accept": "application/json", "User-Agent": _DEFAULT_HTTP_HEADERS["User-Agent"]}
        if self._metaculus_token:
            headers["Authorization"] = f"Token {self._metaculus_token}"
        try:
            resp = await client.get(url, headers=headers, params=params, timeout=httpx.Timeout(6.0))
            if resp.status_code != 200:
                return None, f"Metaculus admin comments HTTP {resp.status_code}"
            data = resp.json()
            comments = data.get("results", []) if isinstance(data, dict) else []
            admin_texts: list[str] = []
            for c in comments:
                if not isinstance(c, dict):
                    continue
                author = c.get("author") or {}
                is_admin = bool(
                    author.get("is_staff")
                    or author.get("is_superuser")
                    or c.get("author_staff_permission") in ("admin", "curator")
                )
                if not is_admin:
                    continue
                txt = str(c.get("text") or "").strip()
                created = str(c.get("created_at") or "").strip()
                if txt:
                    admin_texts.append(f"[{created}] {txt[:800]}")
            if not admin_texts:
                return None, "No admin clarification comments on post"
            return (
                EvidenceItem(
                    source_name="metaculus_admin_comments",
                    category=self.category,
                    title=f"Metaculus Admin Clarifications (post #{post_id})",
                    url=f"https://www.metaculus.com/questions/{post_id}/",
                    published_at=now_iso,
                    cutoff_verified=True,
                    time_cutoff_status="verified_time_cutoff",
                    snippet="\n".join(admin_texts[:5])[:2500],
                    metadata={"source_kind": "metaculus_admin_comments", "count": len(admin_texts)},
                ),
                None,
            )
        except Exception as exc:
            return None, f"Metaculus admin comments error: {type(exc).__name__}"

    async def fetch(
        self,
        question: SanitizedQuestion,
        *,
        domain: str,
        official_urls: list[str],
        cutoff_utc: Optional[datetime],
        strict_no_leakage: bool,
        offline_mode: bool = False,
        mode: RetrievalMode = "backtest",
    ) -> ConnectorOutput:
        if mode != "live":
            if not official_urls:
                return ConnectorOutput(
                    status=SourceStatus(
                        source_name=self.name,
                        category=self.category,
                        time_cutoff_status=self.time_cutoff_status,
                        status="not_applicable",
                        item_count=0,
                        note="No external official resolution URL detected in criteria/fine_print.",
                    ),
                    items=[],
                )

            if strict_no_leakage or offline_mode:
                return ConnectorOutput(
                    status=SourceStatus(
                        source_name=self.name,
                        category=self.category,
                        time_cutoff_status=self.time_cutoff_status,
                        status="skipped_unverified_time_cutoff",
                        item_count=0,
                        note=(
                            f"Identified {len(official_urls)} official URL(s) ({', '.join(official_urls[:2])}), "
                            "but live page scraping is marked unverified_time_cutoff and disabled under strict_no_leakage."
                        ),
                    ),
                    items=[],
                )

        if offline_mode:
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status="verified_time_cutoff",
                    status="skipped_offline_mode",
                    item_count=0,
                    note="Live official resolution page + admin comment fetch skipped in offline mock mode.",
                ),
                items=[],
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        target_urls = [u for u in official_urls if not _is_metaculus_url(u)][:3]
        items: list[EvidenceItem] = []
        notes: list[str] = []

        async def _run(client: httpx.AsyncClient) -> None:
            tasks = [self._fetch_official_url(client, u, now_iso) for u in target_urls]
            tasks.append(self._fetch_admin_comments(client, question.post_id, now_iso))
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    notes.append(f"Fetch exception: {type(res).__name__}")
                    continue
                item, note = res
                if item is not None:
                    items.append(item)
                if note:
                    notes.append(note)

        if self._http_client is not None:
            await _run(self._http_client)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(9.0), follow_redirects=True) as client:
                await _run(client)

        status_label = "fetched" if items else ("not_applicable" if not target_urls else "fetch_unavailable")
        return ConnectorOutput(
            status=SourceStatus(
                source_name=self.name,
                category=self.category,
                time_cutoff_status="verified_time_cutoff",
                status=status_label,
                item_count=len(items),
                note="; ".join(notes[:4]) if notes else f"Fetched {len(items)} live official/admin source(s).",
            ),
            items=items,
        )


class HistoricalFinanceMacroConnector:
    """Verified historical macro/financial series connector (FRED public CSV with release-lag cutoff)."""

    name = "historical_finance_macro_fred"
    category: RetrievalCategory = "historical_finance_macro"
    time_cutoff_status: TimeCutoffStatus = "verified_time_cutoff"

    def __init__(
        self,
        *,
        release_lag_days: int = FRED_RELEASE_LAG_DAYS,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._release_lag_days = max(1, int(release_lag_days))
        self._http_client = http_client

    def _match_series(self, question: SanitizedQuestion) -> list[tuple[str, str, str]]:
        blob = f"{question.title} {question.description} {question.resolution_criteria}".lower()
        matched: list[tuple[str, str, str]] = []
        for keywords, series_id, desc, freq in _FRED_SERIES_RULES:
            if any(_keyword_matches(blob, kw) for kw in keywords):
                matched.append((series_id, desc, freq))
        return matched[:2]

    @staticmethod
    def filter_csv_observations(
        csv_text: str,
        *,
        effective_cutoff: datetime,
    ) -> list[tuple[str, float]]:
        """Parse FRED CSV and retain ONLY observations strictly earlier than `effective_cutoff`."""
        rows = list(csv.reader(io.StringIO(csv_text)))
        valid_points: list[tuple[str, float]] = []
        for row in rows[1:]:
            if len(row) < 2:
                continue
            obs_date_str, val_str = row[0].strip(), row[1].strip()
            obs_dt = parse_utc_datetime(obs_date_str)
            if obs_dt is None or obs_dt >= effective_cutoff:
                continue
            try:
                val = float(val_str)
            except ValueError:
                continue
            valid_points.append((obs_date_str, val))
        return valid_points

    def _match_yfinance_tickers(self, question: SanitizedQuestion) -> list[tuple[str, str]]:
        raw_text = f"{question.title} {question.description} {question.resolution_criteria}"
        blob = raw_text.lower()
        matched: list[tuple[str, str]] = []
        seen: set[str] = set()
        for keywords, ticker, desc in _YFINANCE_KEYWORD_RULES:
            if any(_keyword_matches(blob, kw) for kw in keywords) and ticker not in seen:
                seen.add(ticker)
                matched.append((ticker, desc))
        for m in _EXPLICIT_TICKER_RE.finditer(raw_text):
            sym = m.group(1).upper()
            if sym not in seen and sym not in ("USD", "EUR", "GBP", "UTC", "EDT", "EST", "PST", "PDT"):
                seen.add(sym)
                matched.append((sym, f"Ticker {sym}"))
        return matched[:2]

    def _match_deribit_assets(self, question: SanitizedQuestion) -> list[tuple[str, str, str]]:
        blob = f"{question.title} {question.description} {question.resolution_criteria}".lower()
        matched: list[tuple[str, str, str]] = []
        for keywords, idx_name, perp_name, desc in _DERIBIT_ASSET_RULES:
            if any(_keyword_matches(blob, kw) for kw in keywords):
                matched.append((idx_name, perp_name, desc))
        return matched[:2]

    async def _fetch_yfinance_quote(
        self,
        client: httpx.AsyncClient,
        symbol: str,
        desc: str,
        now_iso: str,
    ) -> tuple[Optional[EvidenceItem], Optional[str]]:
        # 1) Try yfinance library if installed.
        try:
            import yfinance as yf  # type: ignore[import-not-found]

            def _pull_yf() -> Optional[dict[str, float]]:
                hist = yf.Ticker(symbol).history(period="1mo", interval="1d")
                if hist is None or hist.empty:
                    return None
                tail = hist.tail(14)
                closes = [float(x) for x in tail["Close"].dropna().tolist()]
                highs = [float(x) for x in tail["High"].dropna().tolist()] or closes
                lows = [float(x) for x in tail["Low"].dropna().tolist()] or closes
                if not closes:
                    return None
                return {
                    "current": closes[-1],
                    "low_14d": min(lows),
                    "high_14d": max(highs),
                    "start_14d": closes[0],
                    "days": float(len(closes)),
                }

            stats = await asyncio.to_thread(_pull_yf)
            if stats:
                pct_chg = ((stats["current"] - stats["start_14d"]) / stats["start_14d"] * 100.0) if stats["start_14d"] else 0.0
                return (
                    EvidenceItem(
                        source_name="live_market_yfinance",
                        category=self.category,
                        title=f"Live Quote {symbol} ({desc})",
                        url=f"https://finance.yahoo.com/quote/{symbol}",
                        published_at=now_iso,
                        cutoff_verified=True,
                        time_cutoff_status="verified_time_cutoff",
                        snippet=(
                            f"Current price={stats['current']:.4g} | 14d range=[{stats['low_14d']:.4g}, {stats['high_14d']:.4g}] "
                            f"| 14d change={pct_chg:+.2f}% (via yfinance, {int(stats['days'])} sessions)"
                        ),
                        metadata={"provider": "yfinance", "symbol": symbol, **stats},
                    ),
                    None,
                )
        except ImportError:
            pass
        except Exception as exc:
            logger.debug("yfinance pull failed for %s (%s); trying Yahoo chart HTTP fallback.", symbol, exc)

        # 2) Pure-httpx fallback via Yahoo Finance v8 chart JSON API.
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        params = {"range": "1mo", "interval": "1d"}
        try:
            resp = await client.get(url, headers=_DEFAULT_HTTP_HEADERS, params=params, timeout=httpx.Timeout(7.0))
            if resp.status_code != 200:
                return None, f"Yahoo chart {symbol} returned HTTP {resp.status_code}"
            payload = resp.json()
            result_list = ((payload.get("chart") or {}).get("result")) or []
            if not result_list:
                return None, f"Yahoo chart {symbol} returned empty result"
            res = result_list[0]
            meta = res.get("meta") or {}
            quote = (((res.get("indicators") or {}).get("quote")) or [{}])[0]
            closes = [float(x) for x in (quote.get("close") or []) if x is not None][-14:]
            highs = [float(x) for x in (quote.get("high") or []) if x is not None][-14:]
            lows = [float(x) for x in (quote.get("low") or []) if x is not None][-14:]
            current = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0.0))
            if current == 0.0 and not closes:
                return None, f"Yahoo chart {symbol} had no numeric quotes"
            lo_14 = min(lows) if lows else (min(closes) if closes else current)
            hi_14 = max(highs) if highs else (max(closes) if closes else current)
            start_14 = closes[0] if closes else current
            pct_chg = ((current - start_14) / start_14 * 100.0) if start_14 else 0.0
            return (
                EvidenceItem(
                    source_name="live_market_yfinance",
                    category=self.category,
                    title=f"Live Quote {symbol} ({desc})",
                    url=f"https://finance.yahoo.com/quote/{symbol}",
                    published_at=now_iso,
                    cutoff_verified=True,
                    time_cutoff_status="verified_time_cutoff",
                    snippet=(
                        f"Current price={current:.4g} | 14d range=[{lo_14:.4g}, {hi_14:.4g}] "
                        f"| 14d change={pct_chg:+.2f}% (Yahoo Finance 14-session window)"
                    ),
                    metadata={
                        "provider": "yahoo_chart_http",
                        "symbol": symbol,
                        "current": current,
                        "low_14d": lo_14,
                        "high_14d": hi_14,
                    },
                ),
                None,
            )
        except Exception as exc:
            return None, f"Yahoo chart {symbol} error: {type(exc).__name__}"

    async def _fetch_deribit_quote(
        self,
        client: httpx.AsyncClient,
        index_name: str,
        perp_name: str,
        desc: str,
        now_utc: datetime,
    ) -> tuple[Optional[EvidenceItem], Optional[str]]:
        now_iso = now_utc.isoformat()
        idx_url = "https://www.deribit.com/api/v2/public/get_index_price"
        chart_url = "https://www.deribit.com/api/v2/public/get_tradingview_chart_data"
        end_ms = int(now_utc.timestamp() * 1000)
        start_ms = int((now_utc - timedelta(days=14)).timestamp() * 1000)
        try:
            idx_resp, chart_resp = await asyncio.gather(
                client.get(idx_url, params={"index_name": index_name}, timeout=httpx.Timeout(6.0)),
                client.get(
                    chart_url,
                    params={
                        "instrument_name": perp_name,
                        "start_timestamp": start_ms,
                        "end_timestamp": end_ms,
                        "resolution": "1D",
                    },
                    timeout=httpx.Timeout(6.0),
                ),
            )
            if idx_resp.status_code != 200:
                return None, f"Deribit {index_name} returned HTTP {idx_resp.status_code}"
            idx_price = float(((idx_resp.json().get("result") or {}).get("index_price")) or 0.0)
            if idx_price <= 0.0:
                return None, f"Deribit {index_name} returned invalid price"
            low_14 = idx_price
            high_14 = idx_price
            pct_chg = 0.0
            if chart_resp.status_code == 200:
                cres = chart_resp.json().get("result") or {}
                lows = [float(x) for x in (cres.get("low") or []) if x is not None]
                highs = [float(x) for x in (cres.get("high") or []) if x is not None]
                closes = [float(x) for x in (cres.get("close") or []) if x is not None]
                if lows:
                    low_14 = min(min(lows), idx_price)
                if highs:
                    high_14 = max(max(highs), idx_price)
                if closes and closes[0]:
                    pct_chg = (idx_price - closes[0]) / closes[0] * 100.0
            return (
                EvidenceItem(
                    source_name="live_market_deribit",
                    category=self.category,
                    title=f"Deribit Live {desc} ({perp_name})",
                    url=f"https://www.deribit.com/api/v2/public/get_index_price?index_name={index_name}",
                    published_at=now_iso,
                    cutoff_verified=True,
                    time_cutoff_status="verified_time_cutoff",
                    snippet=(
                        f"Current index price=${idx_price:,.2f} | 14d range=[${low_14:,.2f}, ${high_14:,.2f}] "
                        f"| 14d change={pct_chg:+.2f}% (Deribit public spot/perpetual)"
                    ),
                    metadata={
                        "provider": "deribit",
                        "index_name": index_name,
                        "current": idx_price,
                        "low_14d": low_14,
                        "high_14d": high_14,
                    },
                ),
                None,
            )
        except Exception as exc:
            return None, f"Deribit {index_name} error: {type(exc).__name__}"

    async def _fetch_live_quant(
        self,
        question: SanitizedQuestion,
        *,
        offline_mode: bool,
    ) -> ConnectorOutput:
        matched_fred = self._match_series(question)
        matched_yf = self._match_yfinance_tickers(question)
        matched_deribit = self._match_deribit_assets(question)

        if not (matched_fred or matched_yf or matched_deribit):
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status="verified_time_cutoff",
                    status="not_applicable",
                    item_count=0,
                    note="Question does not match yfinance/FRED/Deribit quantitative market routes.",
                ),
                items=[],
            )

        if offline_mode:
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status="verified_time_cutoff",
                    status="skipped_offline_mode",
                    item_count=0,
                    note=(
                        f"Matched live quant routes: yf={[s for s, _ in matched_yf]}, "
                        f"fred={[s for s, _, _ in matched_fred]}, deribit={[s for s, _, _ in matched_deribit]}."
                    ),
                ),
                items=[],
            )

        now_utc = datetime.now(timezone.utc)
        now_iso = now_utc.isoformat()
        items: list[EvidenceItem] = []
        notes: list[str] = []

        async def _run_all(client: httpx.AsyncClient) -> None:
            tasks: list[Any] = []
            for sym, desc in matched_yf:
                tasks.append(self._fetch_yfinance_quote(client, sym, desc, now_iso))
            for idx_name, perp_name, desc in matched_deribit:
                tasks.append(self._fetch_deribit_quote(client, idx_name, perp_name, desc, now_utc))

            if tasks:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for res in results:
                    if isinstance(res, Exception):
                        notes.append(f"Live quant error: {type(res).__name__}")
                        continue
                    it, note = res
                    if it is not None:
                        items.append(it)
                    if note:
                        notes.append(note)

            # FRED latest published observations (up to today, no backtest lag in live mode).
            for series_id, desc, freq in matched_fred:
                end_date = now_utc.strftime("%Y-%m-%d")
                start_date = (now_utc - timedelta(days=400)).strftime("%Y-%m-%d")
                url = (
                    f"https://fred.stlouisfed.org/graph/fredgraph.csv"
                    f"?id={series_id}&cosd={start_date}&coed={end_date}"
                )
                try:
                    resp = await client.get(url, timeout=httpx.Timeout(8.0))
                    if resp.status_code != 200:
                        notes.append(f"FRED {series_id} returned HTTP {resp.status_code}")
                        continue
                    valid_points = self.filter_csv_observations(
                        resp.text,
                        effective_cutoff=now_utc + timedelta(days=1),
                    )
                    if not valid_points:
                        notes.append(f"FRED {series_id} returned no observations")
                        continue
                    recent = valid_points[-14:] if freq == "daily" else valid_points[-8:]
                    vals = [v for _, v in recent]
                    lines = [f"{d}: {v:g}" for d, v in recent[-6:]]
                    if series_id == "PAYEMS" and len(recent) >= 2:
                        diffs = [
                            f"{recent[i][0]} MoM={(recent[i][1] - recent[i - 1][1]) * 1000:+.0f} jobs"
                            for i in range(max(1, len(recent) - 5), len(recent))
                        ]
                        lines.append("Monthly changes: " + "; ".join(diffs))
                    last_date, last_val = recent[-1]
                    items.append(
                        EvidenceItem(
                            source_name="live_market_fred",
                            category=self.category,
                            title=f"FRED Latest {series_id}: {desc}",
                            url=url,
                            published_at=f"{last_date}T00:00:00+00:00",
                            cutoff_verified=True,
                            time_cutoff_status="verified_time_cutoff",
                            snippet=(
                                f"Latest={last_val:g} ({last_date}) | Recent range=[{min(vals):g}, {max(vals):g}] | "
                                + " | ".join(lines)
                            ),
                            metadata={
                                "provider": "fred_live",
                                "series_id": series_id,
                                "frequency": freq,
                                "latest_value": last_val,
                                "latest_date": last_date,
                            },
                        )
                    )
                except Exception as exc:
                    notes.append(f"FRED {series_id} live error: {type(exc).__name__}")

        if self._http_client is not None:
            await _run_all(self._http_client)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0), follow_redirects=True) as client:
                await _run_all(client)

        status_label = "fetched" if items else "fetch_unavailable"
        return ConnectorOutput(
            status=SourceStatus(
                source_name=self.name,
                category=self.category,
                time_cutoff_status="verified_time_cutoff",
                status=status_label,
                item_count=len(items),
                note="; ".join(notes[:4]) if notes else f"Fetched {len(items)} live quant quote/macro series.",
            ),
            items=items,
        )

    async def fetch(
        self,
        question: SanitizedQuestion,
        *,
        domain: str,
        official_urls: list[str],
        cutoff_utc: Optional[datetime],
        strict_no_leakage: bool,
        offline_mode: bool = False,
        mode: RetrievalMode = "backtest",
    ) -> ConnectorOutput:
        if mode == "live":
            return await self._fetch_live_quant(question, offline_mode=offline_mode)

        matched = self._match_series(question)
        if not matched:
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status=self.time_cutoff_status,
                    status="not_applicable",
                    item_count=0,
                    note="Question does not map to a configured FRED historical macro series.",
                ),
                items=[],
            )

        if offline_mode or cutoff_utc is None:
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status=self.time_cutoff_status,
                    status="skipped_offline_mode",
                    item_count=0,
                    note=f"Matched FRED series {[s for s, _, _ in matched]} (skipped in offline mock mode).",
                ),
                items=[],
            )

        items: list[EvidenceItem] = []
        notes: list[str] = []

        async def _fetch_all(client: httpx.AsyncClient) -> None:
            for series_id, desc, freq in matched:
                effective_cutoff = compute_fred_effective_cutoff(
                    cutoff_utc,
                    freq,
                    strict_no_leakage=strict_no_leakage,
                    release_lag_days=self._release_lag_days,
                )
                end_date = effective_cutoff.strftime("%Y-%m-%d")
                start_date = (effective_cutoff - timedelta(days=400)).strftime("%Y-%m-%d")
                url = (
                    f"https://fred.stlouisfed.org/graph/fredgraph.csv"
                    f"?id={series_id}&cosd={start_date}&coed={end_date}"
                )
                try:
                    resp = await client.get(url)
                    if resp.status_code != 200:
                        notes.append(f"FRED {series_id} returned HTTP {resp.status_code}")
                        continue
                    valid_points = self.filter_csv_observations(
                        resp.text,
                        effective_cutoff=effective_cutoff,
                    )

                    if not valid_points:
                        notes.append(f"FRED {series_id} had no pre-cutoff observations (< {end_date})")
                        continue

                    recent = valid_points[-8:]
                    # For payrolls (PAYEMS), also include month-over-month net additions in jobs.
                    lines = [f"{d}: {v:g}" for d, v in recent]
                    if series_id == "PAYEMS" and len(recent) >= 2:
                        diffs = [
                            f"{recent[i][0]} MoM={(recent[i][1] - recent[i - 1][1]) * 1000:+.0f} jobs"
                            for i in range(1, len(recent))
                        ]
                        lines.append("Monthly changes: " + "; ".join(diffs))

                    last_date = recent[-1][0]
                    applied_lag = (
                        self._release_lag_days
                        if (strict_no_leakage and freq in ("monthly", "quarterly"))
                        else 1
                    )
                    items.append(
                        EvidenceItem(
                            source_name=self.name,
                            category=self.category,
                            title=f"FRED {series_id}: {desc} (< {end_date}, lag={applied_lag}d)",
                            url=url,
                            published_at=f"{last_date}T00:00:00+00:00",
                            cutoff_verified=True,
                            time_cutoff_status="verified_time_cutoff",
                            snippet="Recent pre-cutoff observations: " + " | ".join(lines),
                            metadata={
                                "series_id": series_id,
                                "frequency": freq,
                                "release_lag_days": applied_lag,
                                "cutoff_end_date": end_date,
                                "effective_cutoff_utc": effective_cutoff.isoformat(),
                            },
                        )
                    )
                except Exception as exc:
                    notes.append(f"FRED {series_id} fetch error: {type(exc).__name__}")

        if self._http_client is not None:
            await _fetch_all(self._http_client)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(12.0), follow_redirects=True) as client:
                await _fetch_all(client)

        status_label = "fetched" if items else "fetch_unavailable"
        return ConnectorOutput(
            status=SourceStatus(
                source_name=self.name,
                category=self.category,
                time_cutoff_status=self.time_cutoff_status,
                status=status_label,
                item_count=len(items),
                note="; ".join(notes) if notes else f"Fetched {len(items)} verified pre-cutoff FRED series.",
            ),
            items=items,
        )


class GeneralNewsSearchConnector:
    """Live news/web search connector supporting AskNews (72h) and Tavily Search API.

    - If both AskNews and Tavily credentials are configured: queries both in parallel.
    - If only one is configured: queries only the configured provider.
    - If neither is configured: skips cleanly with warning.
    - Strictly excludes `metaculus.com` results to prevent CP leakage.
    """

    name = "general_news_search"
    category: RetrievalCategory = "general_news_search"
    time_cutoff_status: TimeCutoffStatus = "verified_time_cutoff"

    def __init__(
        self,
        asknews_client_id: str = "",
        asknews_client_secret: str = "",
        tavily_api_key: str = "",
        *,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._client_id = asknews_client_id.strip()
        self._client_secret = asknews_client_secret.strip()
        self._tavily_api_key = tavily_api_key.strip()
        self._http_client = http_client

    async def _fetch_asknews_72h(
        self,
        client: httpx.AsyncClient,
        query: str,
        now_utc: datetime,
    ) -> tuple[list[EvidenceItem], Optional[str]]:
        start_ts = int((now_utc - timedelta(hours=72)).timestamp())
        end_ts = int(now_utc.timestamp())
        items: list[EvidenceItem] = []
        try:
            token_resp = await client.post(
                "https://auth.asknews.app/oauth2/token",
                auth=(self._client_id, self._client_secret),
                data={"grant_type": "client_credentials", "scope": "news"},
                timeout=httpx.Timeout(6.0),
            )
            if token_resp.status_code != 200:
                return [], f"AskNews OAuth token failed (HTTP {token_resp.status_code})"
            access_token = str((token_resp.json() or {}).get("access_token") or "").strip()
            if not access_token:
                return [], "AskNews OAuth response missing access_token"

            search_resp = await client.get(
                "https://api.asknews.app/v1/news/search",
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
                params={
                    "query": query,
                    "n_articles": 5,
                    "return_type": "dicts",
                    "method": "nl",
                    "start_timestamp": start_ts,
                    "end_timestamp": end_ts,
                },
                timeout=httpx.Timeout(8.0),
            )
            if search_resp.status_code != 200:
                return [], f"AskNews search failed (HTTP {search_resp.status_code})"
            payload = search_resp.json()
            articles = payload.get("as_dicts") or payload.get("articles") or []
            for art in articles[:5]:
                if not isinstance(art, dict):
                    continue
                art_title = str(art.get("eng_title") or art.get("title") or "").strip()
                art_url = str(art.get("article_url") or art.get("url") or "").strip()
                if art_url and _is_metaculus_url(art_url):
                    continue
                art_summary = str(art.get("summary") or art.get("snippet") or "").strip()
                pub_raw = art.get("pub_date") or art.get("published_at")
                pub_iso = now_utc.isoformat()
                if isinstance(pub_raw, (int, float)):
                    pub_iso = datetime.fromtimestamp(float(pub_raw), tz=timezone.utc).isoformat()
                elif isinstance(pub_raw, str) and pub_raw.strip():
                    parsed_dt = parse_utc_datetime(pub_raw)
                    pub_iso = parsed_dt.isoformat() if parsed_dt else now_utc.isoformat()
                if art_title and art_summary:
                    items.append(
                        EvidenceItem(
                            source_name="asknews_live_72h",
                            category=self.category,
                            title=art_title[:200],
                            url=art_url,
                            published_at=pub_iso,
                            cutoff_verified=True,
                            time_cutoff_status="verified_time_cutoff",
                            snippet=art_summary[:1200],
                            metadata={"provider": "asknews", "window_hours": 72, "query": query},
                        )
                    )
            if not items:
                return [], f"AskNews returned 0 recent (72h) articles for query={query!r}."
            return items, f"AskNews fetched {len(items)} article(s)"
        except Exception as exc:
            return [], f"AskNews live fetch error: {type(exc).__name__}"

    async def _fetch_tavily_live(
        self,
        client: httpx.AsyncClient,
        query: str,
        now_utc: datetime,
    ) -> tuple[list[EvidenceItem], Optional[str]]:
        url = "https://api.tavily.com/search"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._tavily_api_key}",
        }
        now_iso = now_utc.isoformat()

        async def _call(topic: str, days: Optional[int]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
            body: dict[str, Any] = {
                "api_key": self._tavily_api_key,
                "query": query,
                "search_depth": "basic",
                "topic": topic,
                "max_results": 5,
                "include_answer": True,
                "exclude_domains": ["metaculus.com"],
            }
            if days is not None and topic == "news":
                body["days"] = days
            resp = await client.post(url, headers=headers, json=body, timeout=httpx.Timeout(8.0))
            if resp.status_code != 200:
                return None, f"Tavily ({topic}) returned HTTP {resp.status_code}"
            data = resp.json()
            return (data if isinstance(data, dict) else None), None

        items: list[EvidenceItem] = []
        try:
            # First try recent 72-hour news; if empty, broaden to general real-time web search.
            data, err = await _call("news", 3)
            used_topic = "news_72h"
            results = (data.get("results") or []) if data else []
            if not results:
                data_gen, err_gen = await _call("general", None)
                if data_gen and (data_gen.get("results") or data_gen.get("answer")):
                    data = data_gen
                    err = None
                    used_topic = "general_live"
                elif err is None:
                    err = err_gen

            if err and not data:
                return [], err

            if data:
                answer = str(data.get("answer") or "").strip()
                if len(answer) > 30:
                    items.append(
                        EvidenceItem(
                            source_name="tavily_live_search",
                            category=self.category,
                            title=f"Tavily Synthesis ({used_topic}): {query[:120]}",
                            url="",
                            published_at=now_iso,
                            cutoff_verified=True,
                            time_cutoff_status="verified_time_cutoff",
                            snippet=answer[:1400],
                            metadata={"provider": "tavily", "mode": used_topic, "kind": "answer", "query": query},
                        )
                    )
                for res in (data.get("results") or [])[:5]:
                    if not isinstance(res, dict):
                        continue
                    r_url = str(res.get("url") or "").strip()
                    if r_url and _is_metaculus_url(r_url):
                        continue
                    r_title = str(res.get("title") or "").strip()
                    r_content = str(res.get("content") or res.get("snippet") or "").strip()
                    pub_raw = res.get("published_date") or res.get("published_at")
                    pub_iso = now_iso
                    if isinstance(pub_raw, str) and pub_raw.strip():
                        parsed_dt = parse_utc_datetime(pub_raw)
                        if parsed_dt is not None:
                            pub_iso = parsed_dt.isoformat()
                    if r_title and len(r_content) > 20:
                        items.append(
                            EvidenceItem(
                                source_name="tavily_live_search",
                                category=self.category,
                                title=r_title[:200],
                                url=r_url,
                                published_at=pub_iso,
                                cutoff_verified=True,
                                time_cutoff_status="verified_time_cutoff",
                                snippet=r_content[:1200],
                                metadata={
                                    "provider": "tavily",
                                    "mode": used_topic,
                                    "score": res.get("score"),
                                    "query": query,
                                },
                            )
                        )
            if not items:
                return [], f"Tavily returned 0 valid results for query={query!r}."
            return items, f"Tavily ({used_topic}) fetched {len(items)} item(s)"
        except Exception as exc:
            return [], f"Tavily live fetch error: {type(exc).__name__}"

    async def fetch(
        self,
        question: SanitizedQuestion,
        *,
        domain: str,
        official_urls: list[str],
        cutoff_utc: Optional[datetime],
        strict_no_leakage: bool,
        offline_mode: bool = False,
        mode: RetrievalMode = "backtest",
    ) -> ConnectorOutput:
        has_asknews = bool(self._client_id and self._client_secret)
        has_tavily = bool(self._tavily_api_key)

        if not has_asknews and not has_tavily:
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status="unverified_time_cutoff",
                    status="disabled_missing_credentials",
                    item_count=0,
                    note=(
                        "Neither ASKNEWS_CLIENT_ID/SECRET nor TAVILY_API_KEY configured; "
                        "live news/web search skipped cleanly."
                    ),
                ),
                items=[],
            )

        if offline_mode or (mode != "live" and cutoff_utc is None):
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status="verified_time_cutoff",
                    status="skipped_offline_mode",
                    item_count=0,
                    note="News/web search credentials detected; skipped in offline mock mode.",
                ),
                items=[],
            )

        if mode != "live":
            assert cutoff_utc is not None
            if not has_asknews:
                return ConnectorOutput(
                    status=SourceStatus(
                        source_name=self.name,
                        category=self.category,
                        time_cutoff_status="unverified_time_cutoff",
                        status="skipped_unverified_time_cutoff",
                        item_count=0,
                        note="Tavily web search lacks strict historical cutoff in backtest mode; disabled.",
                    ),
                    items=[],
                )
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status="verified_time_cutoff",
                    status="hook_ready",
                    item_count=0,
                    note=f"AskNews hook configured with strict end_timestamp={int(cutoff_utc.timestamp())}.",
                ),
                items=[],
            )

        now_utc = datetime.now(timezone.utc)
        query = _build_search_query(question.title, max_terms=8)
        items: list[EvidenceItem] = []
        notes: list[str] = []

        async def _run_providers(client: httpx.AsyncClient) -> None:
            tasks: list[Any] = []
            if has_asknews:
                tasks.append(self._fetch_asknews_72h(client, query, now_utc))
            if has_tavily:
                tasks.append(self._fetch_tavily_live(client, query, now_utc))
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    notes.append(f"Search provider error: {type(res).__name__}")
                    continue
                found, note = res
                items.extend(found)
                if note:
                    notes.append(note)

        if self._http_client is not None:
            await _run_providers(self._http_client)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0), follow_redirects=True) as client:
                await _run_providers(client)

        status_label = "fetched" if items else "fetch_unavailable"
        return ConnectorOutput(
            status=SourceStatus(
                source_name=self.name,
                category=self.category,
                time_cutoff_status="verified_time_cutoff",
                status=status_label,
                item_count=len(items),
                note="; ".join(notes) if notes else f"Fetched {len(items)} live news/web item(s).",
            ),
            items=items,
        )


class PredictionMarketAnchorConnector:
    """External prediction market anchor connector (Polymarket / Manifold public APIs only).

    STRICTLY NEVER queries Metaculus community predictions (CP).
    Disabled under `mode="backtest"` with `strict_no_leakage=True`.
    """

    name = "prediction_market_anchor"
    category: RetrievalCategory = "prediction_market_anchor"
    time_cutoff_status: TimeCutoffStatus = "unverified_time_cutoff"

    def __init__(self, *, http_client: Optional[httpx.AsyncClient] = None) -> None:
        self._http_client = http_client

    async def _search_manifold(
        self,
        client: httpx.AsyncClient,
        question_title: str,
        query: str,
        now_iso: str,
    ) -> tuple[list[EvidenceItem], Optional[str]]:
        url = "https://api.manifold.markets/v0/search-markets"
        try:
            resp = await client.get(
                url,
                params={"term": query, "limit": 5, "filter": "open"},
                headers=_DEFAULT_HTTP_HEADERS,
                timeout=httpx.Timeout(6.0),
            )
            if resp.status_code != 200:
                return [], f"Manifold HTTP {resp.status_code}"
            markets = resp.json()
            if not isinstance(markets, list):
                return [], None
            matched: list[tuple[float, EvidenceItem]] = []
            for m in markets:
                if not isinstance(m, dict) or m.get("isResolved"):
                    continue
                m_title = str(m.get("question") or "").strip()
                m_url = str(m.get("url") or "").strip()
                if not m_title or _is_metaculus_url(m_url):
                    continue
                score, overlap = _lexical_relevance(question_title, m_title)
                if overlap < 2 or score < 0.30:
                    continue
                prob = m.get("probability")
                prob_str = f"P(Yes)={float(prob):.3f}" if isinstance(prob, (int, float)) else "prob=N/A"
                vol = float(m.get("volume") or 0.0)
                liq = float(m.get("totalLiquidity") or 0.0)
                matched.append(
                    (
                        score,
                        EvidenceItem(
                            source_name="prediction_market_manifold",
                            category=self.category,
                            title=f"Manifold Market: {m_title[:180]}",
                            url=m_url,
                            published_at=now_iso,
                            cutoff_verified=True,
                            time_cutoff_status="verified_time_cutoff",
                            snippet=(
                                f"Manifold live odds: {prob_str} | volume={vol:,.0f} | "
                                f"liquidity={liq:,.0f} | relevance={score:.2f}"
                            ),
                            metadata={
                                "provider": "manifold",
                                "probability": float(prob) if isinstance(prob, (int, float)) else None,
                                "volume": vol,
                                "relevance": round(score, 3),
                            },
                        ),
                    )
                )
            matched.sort(key=lambda x: x[0], reverse=True)
            return [it for _, it in matched[:2]], None
        except Exception as exc:
            return [], f"Manifold error: {type(exc).__name__}"

    async def _search_polymarket(
        self,
        client: httpx.AsyncClient,
        question_title: str,
        query: str,
        now_iso: str,
    ) -> tuple[list[EvidenceItem], Optional[str]]:
        url = "https://gamma-api.polymarket.com/public-search"
        try:
            resp = await client.get(
                url,
                params={"q": query},
                headers=_DEFAULT_HTTP_HEADERS,
                timeout=httpx.Timeout(6.0),
            )
            if resp.status_code != 200:
                return [], f"Polymarket HTTP {resp.status_code}"
            data = resp.json()
            candidates: list[dict[str, Any]] = []
            if isinstance(data, dict):
                for ev in (data.get("events") or [])[:8]:
                    if isinstance(ev, dict):
                        ev_markets = ev.get("markets") or []
                        if isinstance(ev_markets, list) and ev_markets:
                            for mk in ev_markets[:3]:
                                if isinstance(mk, dict):
                                    candidates.append(mk)
                        else:
                            candidates.append(ev)
                for mk in (data.get("markets") or [])[:8]:
                    if isinstance(mk, dict):
                        candidates.append(mk)
            elif isinstance(data, list):
                candidates = [x for x in data[:10] if isinstance(x, dict)]

            matched: list[tuple[float, EvidenceItem]] = []
            seen_titles: set[str] = set()
            for mk in candidates:
                if mk.get("closed") is True:
                    continue
                m_title = str(mk.get("question") or mk.get("title") or "").strip()
                if not m_title or m_title in seen_titles:
                    continue
                seen_titles.add(m_title)
                score, overlap = _lexical_relevance(question_title, m_title)
                if overlap < 2 or score < 0.30:
                    continue

                outcomes_raw = mk.get("outcomes")
                prices_raw = mk.get("outcomePrices")
                try:
                    outcomes = json.loads(outcomes_raw) if isinstance(outcomes_raw, str) else outcomes_raw
                except Exception:
                    outcomes = None
                try:
                    prices = json.loads(prices_raw) if isinstance(prices_raw, str) else prices_raw
                except Exception:
                    prices = None

                odds_parts: list[str] = []
                if isinstance(outcomes, list) and isinstance(prices, list) and len(outcomes) == len(prices):
                    for o, p in zip(outcomes[:4], prices[:4]):
                        try:
                            odds_parts.append(f"{o}={float(p):.3f}")
                        except (TypeError, ValueError):
                            continue
                odds_str = ", ".join(odds_parts) if odds_parts else "odds=N/A"
                slug = str(mk.get("slug") or "").strip()
                m_url = f"https://polymarket.com/event/{slug}" if slug else "https://polymarket.com"
                vol = float(mk.get("volumeNum") or mk.get("volume") or 0.0)
                matched.append(
                    (
                        score,
                        EvidenceItem(
                            source_name="prediction_market_polymarket",
                            category=self.category,
                            title=f"Polymarket: {m_title[:180]}",
                            url=m_url,
                            published_at=now_iso,
                            cutoff_verified=True,
                            time_cutoff_status="verified_time_cutoff",
                            snippet=(
                                f"Polymarket live odds: {odds_str} | volume=${vol:,.0f} | relevance={score:.2f}"
                            ),
                            metadata={
                                "provider": "polymarket",
                                "odds": odds_str,
                                "volume": vol,
                                "relevance": round(score, 3),
                            },
                        ),
                    )
                )
            matched.sort(key=lambda x: x[0], reverse=True)
            return [it for _, it in matched[:2]], None
        except Exception as exc:
            return [], f"Polymarket error: {type(exc).__name__}"

    async def fetch(
        self,
        question: SanitizedQuestion,
        *,
        domain: str,
        official_urls: list[str],
        cutoff_utc: Optional[datetime],
        strict_no_leakage: bool,
        offline_mode: bool = False,
        mode: RetrievalMode = "backtest",
    ) -> ConnectorOutput:
        if mode != "live":
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status=self.time_cutoff_status,
                    status="skipped_unverified_time_cutoff" if strict_no_leakage else "placeholder_not_enabled",
                    item_count=0,
                    note=(
                        "Live prediction market endpoints lack verified historical pre-cutoff snapshot "
                        "support for resolved questions; marked unverified_time_cutoff and disabled."
                    ),
                ),
                items=[],
            )

        if offline_mode:
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status="verified_time_cutoff",
                    status="skipped_offline_mode",
                    item_count=0,
                    note="Polymarket/Manifold anchor lookup skipped in offline mock mode.",
                ),
                items=[],
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        query = _build_search_query(question.title, max_terms=5)
        items: list[EvidenceItem] = []
        notes: list[str] = []

        async def _run(client: httpx.AsyncClient) -> None:
            results = await asyncio.gather(
                self._search_polymarket(client, question.title, query, now_iso),
                self._search_manifold(client, question.title, query, now_iso),
                return_exceptions=True,
            )
            for res in results:
                if isinstance(res, Exception):
                    notes.append(f"Market search error: {type(res).__name__}")
                    continue
                found, note = res
                items.extend(found)
                if note:
                    notes.append(note)

        if self._http_client is not None:
            await _run(self._http_client)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8.0), follow_redirects=True) as client:
                await _run(client)

        status_label = "fetched" if items else "no_high_relevance_match"
        return ConnectorOutput(
            status=SourceStatus(
                source_name=self.name,
                category=self.category,
                time_cutoff_status="verified_time_cutoff",
                status=status_label,
                item_count=len(items),
                note="; ".join(notes[:4]) if notes else (
                    f"Matched {len(items)} high-relevance external market(s) (Polymarket/Manifold)."
                    if items
                    else f"No high-relevance open market found on Polymarket/Manifold for query={query!r}."
                ),
            ),
            items=items,
        )


_COMPRESS_SYSTEM_PROMPT = (
    "You are a disciplined forecasting research analyst. Summarize ONLY the verified pre-cutoff "
    "information provided. Do NOT speculate about events after scheduled_close_time and do NOT "
    "predict probabilities yet. Output strictly valid JSON."
)


def _build_compression_messages(
    question: SanitizedQuestion,
    regex_domain: str,
    regex_official_urls: list[str],
    verified_items: list[EvidenceItem],
    source_statuses: list[SourceStatus],
) -> list[dict[str, str]]:
    evidence_text_blocks: list[str] = []
    for idx, item in enumerate(verified_items, 1):
        evidence_text_blocks.append(
            f"[{idx}] ({item.source_name} | published_at={item.published_at})\n"
            f"Title: {item.title}\n"
            f"Snippet: {item.snippet[:1600]}"
        )
    status_lines = [
        f"- {st.source_name}: status={st.status} ({st.time_cutoff_status}) | {st.note}"
        for st in source_statuses
    ]

    user_prompt = (
        "TASK_MODE: retrieval_plan_and_compress\n"
        f"Title: {question.title}\n"
        f"Type: {question.type} | Unit: {question.unit or '(none)'}\n"
        f"Window: open_time={question.open_time} | scheduled_close_time={question.scheduled_close_time}\n"
        f"Regex Domain Guess: {regex_domain}\n"
        f"Regex Official Resolution URLs: {json.dumps(regex_official_urls, ensure_ascii=False)}\n"
        f"Options: {json.dumps(question.options, ensure_ascii=False) if question.options else 'null'}\n"
        f"Scaling: min={question.scaling.range_min}, max={question.scaling.range_max}, "
        f"open_lower={question.open_lower_bound}, open_upper={question.open_upper_bound}\n\n"
        f"=== VERIFIED PRE-CUTOFF EVIDENCE ITEMS ({len(verified_items)}) ===\n"
        + "\n\n".join(evidence_text_blocks)
        + "\n\n=== EXTERNAL SOURCE AUDIT ===\n"
        + "\n".join(status_lines)
        + "\n\nCompress the above into a compact structured JSON object with keys:\n"
        '- "domain": concise domain tag\n'
        '- "official_resolution_urls": list of official resolution URL strings\n'
        '- "search_queries": 2-3 targeted pre-cutoff queries for future live retrieval\n'
        '- "key_facts": 3-6 concise bullet strings of concrete pre-cutoff facts\n'
        '- "baseline_metrics": 1-4 numeric/historical baseline strings mentioned in text/data\n'
        '- "key_dates_and_deadlines": 1-4 key dates/timezones for resolution\n'
        '- "resolution_edge_cases": 1-4 critical fine_print / unit / bound caveats\n'
        '- "information_gaps": 1-3 missing pre-cutoff facts due to unavailable/disabled sources\n'
        '- "compressed_summary": 2-4 dense sentences summarizing the verified state as of open_time\n'
        "Be concise. Return ONLY valid JSON."
    )
    return [
        {"role": "system", "content": _COMPRESS_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _coerce_str_list(value: Any, fallback: Optional[list[str]] = None) -> list[str]:
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return list(fallback) if fallback else []


class RetrievalPipeline:
    """Orchestrates domain/URL identification, backtest/live connectors, cheap-LLM compression, and caching."""

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        config: AppConfig,
        *,
        connectors: Optional[list[RetrievalConnector]] = None,
        offline_mode: bool = False,
        mode: RetrievalMode = "backtest",
        connector_timeout_seconds: Optional[float] = None,
    ) -> None:
        self._llm = llm_client
        self._config = config
        self._offline_mode = offline_mode
        self._mode: RetrievalMode = mode
        self._connector_timeout = float(
            connector_timeout_seconds
            if connector_timeout_seconds is not None
            else config.live_connector_timeout_seconds
        )
        self._connectors: list[RetrievalConnector] = connectors or [
            OfficialResolutionPageConnector(
                metaculus_api_base=config.metaculus_api_base,
                metaculus_token=config.metaculus_token,
            ),
            HistoricalFinanceMacroConnector(),
            GeneralNewsSearchConnector(
                asknews_client_id=config.asknews_client_id,
                asknews_client_secret=config.asknews_client_secret,
                tavily_api_key=config.tavily_api_key,
            ),
            PredictionMarketAnchorConnector(),
        ]

    def cache_path_for(self, post_id: int) -> Path:
        return self._config.evidence_cache_dir / f"{post_id}.json"

    def load_cached_bundle(self, post_id: int) -> Optional[EvidenceBundle]:
        path = self.cache_path_for(post_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            bundle = EvidenceBundle.model_validate(data)
            assert_no_forbidden_fields(bundle.model_dump())
            return bundle
        except Exception as exc:
            logger.warning("Failed to load cached bundle %s (%s); will rebuild.", path, exc)
            return None

    async def _run_connector_safe(
        self,
        conn: RetrievalConnector,
        question: SanitizedQuestion,
        *,
        domain: str,
        official_urls: list[str],
        cutoff_utc: Optional[datetime],
        strict_no_leakage: bool,
        effective_mode: RetrievalMode,
    ) -> tuple[ConnectorOutput, Optional[str]]:
        try:
            out = await asyncio.wait_for(
                conn.fetch(
                    question,
                    domain=domain,
                    official_urls=official_urls,
                    cutoff_utc=cutoff_utc,
                    strict_no_leakage=strict_no_leakage,
                    offline_mode=self._offline_mode,
                    mode=effective_mode,
                ),
                timeout=self._connector_timeout,
            )
            return out, None
        except (asyncio.TimeoutError, TimeoutError):
            warn = f"Connector {conn.name} timed out after {self._connector_timeout:.1f}s; skipped cleanly."
            logger.warning("%s", warn)
            return (
                ConnectorOutput(
                    status=SourceStatus(
                        source_name=conn.name,
                        category=conn.category,
                        time_cutoff_status=conn.time_cutoff_status,
                        status="timeout",
                        item_count=0,
                        note=warn,
                    ),
                    items=[],
                ),
                warn,
            )
        except Exception as exc:
            warn = f"Connector {conn.name} failed ({type(exc).__name__}: {exc}); skipped cleanly."
            logger.warning("%s", warn)
            return (
                ConnectorOutput(
                    status=SourceStatus(
                        source_name=conn.name,
                        category=conn.category,
                        time_cutoff_status=conn.time_cutoff_status,
                        status="error",
                        item_count=0,
                        note=warn,
                    ),
                    items=[],
                ),
                warn,
            )

    async def retrieve_live(self, question: SanitizedQuestion) -> EvidenceBundle:
        """Convenience helper for live tournament mode (no historical cutoff, never overwrites backtest cache)."""
        bundle, _, _ = await self.build_or_load_bundle(question, refresh_cache=True, mode="live")
        return bundle

    async def build_or_load_bundle(
        self,
        question: SanitizedQuestion,
        *,
        refresh_cache: bool = False,
        mode: Optional[RetrievalMode] = None,
    ) -> tuple[EvidenceBundle, Path, bool]:
        """Return (EvidenceBundle, cache_path, from_cache)."""
        if not isinstance(question, SanitizedQuestion):
            raise TypeError("RetrievalPipeline only accepts SanitizedQuestion.")
        assert_no_forbidden_fields(question)

        effective_mode: RetrievalMode = mode or self._mode
        is_live = effective_mode == "live"
        cache_path = self.cache_path_for(question.post_id)

        if not is_live and not refresh_cache:
            cached = self.load_cached_bundle(question.post_id)
            if cached is not None:
                return cached, cache_path, True

        cutoff_utc = None if is_live else parse_utc_datetime(question.scheduled_close_time)
        open_utc = parse_utc_datetime(question.open_time)
        embedded_pub = (
            open_utc.isoformat()
            if open_utc is not None
            else (
                (cutoff_utc - timedelta(hours=1)).isoformat()
                if cutoff_utc is not None
                else datetime.now(timezone.utc).isoformat()
            )
        )

        regex_domain = classify_domain_regex(question)
        official_urls, bg_urls = extract_urls_from_question(question)

        # Always include verified question-embedded context.
        embedded_text_parts = []
        if question.description:
            embedded_text_parts.append(f"Description:\n{question.description}")
        if question.resolution_criteria:
            embedded_text_parts.append(f"Resolution Criteria:\n{question.resolution_criteria}")
        if question.fine_print:
            embedded_text_parts.append(f"Fine Print:\n{question.fine_print}")

        raw_items: list[EvidenceItem] = [
            EvidenceItem(
                source_name="question_embedded_context",
                category="question_embedded_context",
                title=f"Question Context: {question.title}",
                url=question.url,
                published_at=embedded_pub,
                cutoff_verified=True,
                time_cutoff_status="verified_time_cutoff",
                snippet="\n\n".join(embedded_text_parts),
                metadata={
                    "official_resolution_urls": official_urls,
                    "background_urls": bg_urls,
                },
            )
        ]

        source_statuses: list[SourceStatus] = [
            SourceStatus(
                source_name="question_embedded_context",
                category="question_embedded_context",
                time_cutoff_status="verified_time_cutoff",
                status="fetched",
                item_count=1,
                note="Author-supplied background, resolution criteria, and fine print.",
            )
        ]

        effective_strict = False if is_live else self._config.strict_no_leakage

        # Query all configured connectors concurrently with independent per-connector timeouts.
        connector_runs = await asyncio.gather(
            *[
                self._run_connector_safe(
                    conn,
                    question,
                    domain=regex_domain,
                    official_urls=official_urls,
                    cutoff_utc=cutoff_utc,
                    strict_no_leakage=effective_strict,
                    effective_mode=effective_mode,
                )
                for conn in self._connectors
            ]
        )

        warnings: list[str] = []
        for out, conn_warn in connector_runs:
            source_statuses.append(out.status)
            raw_items.extend(out.items)
            if conn_warn:
                warnings.append(conn_warn)
            if is_live and out.status.status == "disabled_missing_credentials":
                warn_msg = f"[{out.status.source_name}] {out.status.note}"
                logger.warning("%s", warn_msg)
                warnings.append(warn_msg)

        # In backtest mode enforce strict historical time-cutoff; in live mode retain live items.
        if is_live:
            verified_items = raw_items
        else:
            verified_items, cutoff_warnings = enforce_time_cutoff(
                raw_items,
                cutoff_utc=cutoff_utc,
                strict_no_leakage=self._config.strict_no_leakage,
            )
            warnings.extend(cutoff_warnings)

        has_verified_live_evidence = any(
            it.category != "question_embedded_context" and len(it.snippet.strip()) > 20
            for it in verified_items
        )

        # Compress verified evidence strictly using the cheap model (DEEPSEEK_MODEL / deepseek-flash).
        started = time.perf_counter()
        usage = TokenUsage()
        parsed_summary: Optional[dict[str, Any]] = None
        try:
            messages = _build_compression_messages(
                question=question,
                regex_domain=regex_domain,
                regex_official_urls=official_urls,
                verified_items=verified_items,
                source_statuses=source_statuses,
            )
            resp = await self._llm.acomplete(
                messages,
                model=self._config.deepseek_model,
                max_tokens=max(self._config.max_tokens, 4096),
                temperature=0.1,
            )
            usage = resp.usage
            parsed_summary = extract_json_object(resp.content)
            if parsed_summary is None and resp.reasoning_content:
                parsed_summary = extract_json_object(resp.reasoning_content)
        except Exception as exc:
            warnings.append(f"Evidence compression LLM failed ({type(exc).__name__}); used deterministic fallback.")
        comp_latency = time.perf_counter() - started

        if parsed_summary:
            final_domain = str(parsed_summary.get("domain") or regex_domain).strip() or regex_domain
            llm_urls = _coerce_str_list(parsed_summary.get("official_resolution_urls"), official_urls)
            merged_urls = list(dict.fromkeys(official_urls + llm_urls))
            search_queries = _coerce_str_list(
                parsed_summary.get("search_queries"),
                [question.title],
            )
            compressed_text = str(parsed_summary.get("compressed_summary") or "").strip()
            if not compressed_text:
                compressed_text = (question.description or question.resolution_criteria)[:600]
            summary = StructuredFactSummary(
                domain=final_domain,
                official_resolution_urls=merged_urls,
                key_facts=_coerce_str_list(parsed_summary.get("key_facts")),
                baseline_metrics=_coerce_str_list(parsed_summary.get("baseline_metrics")),
                key_dates_and_deadlines=_coerce_str_list(parsed_summary.get("key_dates_and_deadlines")),
                resolution_edge_cases=_coerce_str_list(parsed_summary.get("resolution_edge_cases")),
                information_gaps=_coerce_str_list(parsed_summary.get("information_gaps")),
                compressed_summary=compressed_text,
            )
        else:
            warnings.append("Evidence compression fell back to deterministic summary extraction.")
            final_domain = regex_domain
            merged_urls = official_urls
            search_queries = [question.title]
            summary = StructuredFactSummary(
                domain=final_domain,
                official_resolution_urls=merged_urls,
                key_facts=[item.snippet[:280].replace("\n", " ") for item in verified_items[:4]],
                baseline_metrics=[],
                key_dates_and_deadlines=[
                    f"open_time={question.open_time}",
                    f"scheduled_close_time={question.scheduled_close_time}",
                ],
                resolution_edge_cases=[question.fine_print[:280]] if question.fine_print else [],
                information_gaps=[
                    st.note for st in source_statuses if st.status.startswith(("skipped", "disabled", "timeout", "error"))
                ],
                compressed_summary=(question.description or question.resolution_criteria)[:600]
                or question.title,
            )

        bundle = EvidenceBundle(
            post_id=question.post_id,
            question_id=question.question_id,
            title=question.title,
            question_type=question.type,
            open_time=question.open_time,
            scheduled_close_time=question.scheduled_close_time,
            strict_no_leakage=effective_strict,
            retrieval_mode=effective_mode,
            has_verified_live_evidence=has_verified_live_evidence,
            domain=final_domain,
            official_resolution_urls=merged_urls,
            search_queries=search_queries,
            source_statuses=source_statuses,
            items=verified_items,
            summary=summary,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            compression_usage=usage,
            compression_latency_seconds=round(comp_latency, 4),
            warnings=warnings,
        )
        assert_no_forbidden_fields(bundle.model_dump())

        if not is_live:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(bundle.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return bundle, cache_path, False
