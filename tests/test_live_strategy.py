"""Unit tests for Step 2: live retrieval mode, binary-only Python agent, and humility shrinkage."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.config import AppConfig, resolve_prod_models
from src.forecaster import TwoStageForecaster, apply_no_evidence_humility_shrinkage
from src.llm_client import LLMResponse, MockLLMClient
from src.retrieval import (
    ConnectorOutput,
    GeneralNewsSearchConnector,
    HistoricalFinanceMacroConnector,
    OfficialResolutionPageConnector,
    PredictionMarketAnchorConnector,
    RetrievalPipeline,
)
from src.run_live import normalize_metaculus_api_post, select_diverse_questions
from src.run_stage1 import load_sanitized_questions
from src.schemas import (
    BinaryPrediction,
    DiscretePrediction,
    EvidenceBundle,
    EvidenceItem,
    MultipleChoicePrediction,
    NumericPrediction,
    SanitizedQuestion,
    ScalingSpec,
    SourceStatus,
    StructuredFactSummary,
    TokenUsage,
)

DATASET_PATH = Path(__file__).resolve().parent.parent / "futureeval_summer2026_20q.json"


# ---------------------------------------------------------------------------
# 1. Live Retrieval Connectors & Parallel Fault Isolation
# ---------------------------------------------------------------------------


def test_live_official_resolution_page_and_admin_comments():
    q = SanitizedQuestion(
        post_id=99001,
        question_id=99002,
        title="Will the official report exceed 100?",
        type="binary",
        resolution_criteria=(
            "Resolves based on https://official.example.gov/report and "
            "https://www.metaculus.com/questions/99001/ (must be ignored)."
        ),
        fine_print="Check https://official.example.gov/report for updates.",
    )

    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested.append(url)
        if "official.example.gov/report" in url:
            html = (
                "<html><head><title>Official Agency Report</title><style>body{}</style></head>"
                "<body><script>var x=1;</script><h1>Monthly Data</h1>"
                "<p>The latest verified official figure stands at 98.4 units as of today.</p></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if "/comments/" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "author": {"is_staff": True},
                            "created_at": "2026-12-20T10:00:00Z",
                            "text": "Admin clarification: preliminary estimates count.",
                        },
                        {
                            "author": {"is_staff": False},
                            "created_at": "2026-12-21T10:00:00Z",
                            "text": "Random user opinion about CP 85% (must be ignored).",
                        },
                    ]
                },
            )
        return httpx.Response(404)

    async def _run() -> ConnectorOutput:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            conn = OfficialResolutionPageConnector(
                metaculus_api_base="https://www.metaculus.com/api",
                metaculus_token="tok-123",
                http_client=client,
            )
            return await conn.fetch(
                q,
                domain="general",
                official_urls=["https://official.example.gov/report", "https://www.metaculus.com/questions/99001/"],
                cutoff_utc=None,
                strict_no_leakage=False,
                offline_mode=False,
                mode="live",
            )

    out = asyncio.run(_run())
    assert out.status.status == "fetched"
    assert len(out.items) == 2
    assert all("metaculus.com/questions/" not in u for u in requested)
    combined = "\n".join(it.snippet for it in out.items)
    assert "98.4 units" in combined
    assert "Admin clarification" in combined
    assert "Random user opinion" not in combined


def test_live_asknews_skips_without_creds_and_fetches_72h_with_creds():
    q = SanitizedQuestion(
        post_id=99010,
        question_id=99011,
        title="Will the Federal Reserve cut interest rates in January?",
        type="binary",
    )

    # Without credentials -> skipped cleanly, no error
    no_cred_conn = GeneralNewsSearchConnector()
    out_skip = asyncio.run(
        no_cred_conn.fetch(
            q,
            domain="macroeconomics",
            official_urls=[],
            cutoff_utc=None,
            strict_no_leakage=False,
            offline_mode=False,
            mode="live",
        )
    )
    assert out_skip.status.status == "disabled_missing_credentials"
    assert out_skip.items == []

    # With credentials -> OAuth + 72h search
    seen_params: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if "oauth2/token" in str(request.url):
            return httpx.Response(200, json={"access_token": "asknews-tok"})
        if "/v1/news/search" in str(request.url):
            seen_params.update(dict(request.url.params))
            return httpx.Response(
                200,
                json={
                    "as_dicts": [
                        {
                            "eng_title": "Fed officials signal patience ahead of January meeting",
                            "article_url": "https://news.example.com/fed-jan",
                            "summary": "Multiple FOMC members indicated rates will likely hold steady in January.",
                            "pub_date": 1766600000,
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async def _run() -> ConnectorOutput:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            conn = GeneralNewsSearchConnector("cid", "csec", http_client=client)
            return await conn.fetch(
                q,
                domain="macroeconomics",
                official_urls=[],
                cutoff_utc=None,
                strict_no_leakage=False,
                offline_mode=False,
                mode="live",
            )

    out_ok = asyncio.run(_run())
    assert out_ok.status.status == "fetched"
    assert len(out_ok.items) == 1
    assert "FOMC" in out_ok.items[0].snippet
    assert int(seen_params["end_timestamp"]) - int(seen_params["start_timestamp"]) == 72 * 3600


def test_live_quant_routing_deribit_and_yahoo_chart_fallback():
    q_btc = SanitizedQuestion(
        post_id=99020,
        question_id=99021,
        title="What will be the price of Bitcoin (BTC) and the S&P 500 next Friday?",
        type="numeric",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "deribit.com" in url and "get_index_price" in url:
            return httpx.Response(200, json={"result": {"index_price": 98500.5}})
        if "deribit.com" in url and "get_tradingview_chart_data" in url:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "low": [92000.0, 94000.0, 95500.0],
                        "high": [99200.0, 100500.0, 99800.0],
                        "close": [93000.0, 96000.0, 98500.5],
                    }
                },
            )
        if "query1.finance.yahoo.com" in url:
            return httpx.Response(
                200,
                json={
                    "chart": {
                        "result": [
                            {
                                "meta": {"regularMarketPrice": 6050.25},
                                "indicators": {
                                    "quote": [
                                        {
                                            "close": [5950.0, 6000.0, 6050.25],
                                            "low": [5920.0, 5970.0, 6010.0],
                                            "high": [5990.0, 6040.0, 6075.0],
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    async def _run() -> ConnectorOutput:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            conn = HistoricalFinanceMacroConnector(http_client=client)
            return await conn.fetch(
                q_btc,
                domain="finance_fx",
                official_urls=[],
                cutoff_utc=None,
                strict_no_leakage=False,
                offline_mode=False,
                mode="live",
            )

    out = asyncio.run(_run())
    assert out.status.status == "fetched"
    sources = {it.source_name for it in out.items}
    assert "live_market_deribit" in sources
    assert "live_market_yfinance" in sources
    joined = "\n".join(it.snippet for it in out.items)
    assert "98,500.50" in joined
    assert "14d range" in joined

    # Word-boundary guard: 'whether' / 'methods' must NOT falsely trigger Deribit 'eth'
    q_election = SanitizedQuestion(
        post_id=99022,
        question_id=99023,
        title="Whether the Democratic candidate wins by a large margin?",
        description="Resolves based on official election methods.",
        type="binary",
    )
    conn_check = HistoricalFinanceMacroConnector()
    assert conn_check._match_deribit_assets(q_election) == []
    assert conn_check._match_yfinance_tickers(q_election) == []


def test_live_prediction_market_anchor_polymarket_and_manifold_never_metaculus():
    q = SanitizedQuestion(
        post_id=99030,
        question_id=99031,
        title="Will SpaceX Starship reach orbital velocity before July 2026?",
        type="binary",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert "metaculus.com" not in url
        if "gamma-api.polymarket.com" in url:
            return httpx.Response(
                200,
                json={
                    "events": [
                        {
                            "markets": [
                                {
                                    "question": "Will SpaceX Starship reach orbital velocity before July 2026?",
                                    "closed": False,
                                    "outcomes": '["Yes", "No"]',
                                    "outcomePrices": '["0.72", "0.28"]',
                                    "volumeNum": 450000,
                                    "slug": "spacex-starship-orbital-2026",
                                }
                            ]
                        }
                    ]
                },
            )
        if "api.manifold.markets" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "question": "SpaceX Starship orbital velocity before July 2026?",
                        "isResolved": False,
                        "probability": 0.68,
                        "volume": 12000,
                        "totalLiquidity": 3500,
                        "url": "https://manifold.markets/user/starship-orbital",
                    },
                    {
                        "question": "Unrelated local sports championship?",
                        "isResolved": False,
                        "probability": 0.50,
                        "volume": 99999,
                        "url": "https://manifold.markets/user/sports",
                    },
                ],
            )
        return httpx.Response(404)

    async def _run() -> ConnectorOutput:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            conn = PredictionMarketAnchorConnector(http_client=client)
            return await conn.fetch(
                q,
                domain="general",
                official_urls=[],
                cutoff_utc=None,
                strict_no_leakage=False,
                offline_mode=False,
                mode="live",
            )

    out = asyncio.run(_run())
    assert out.status.status == "fetched"
    assert len(out.items) == 2
    assert all("sports" not in it.title.lower() for it in out.items)
    assert any("0.720" in it.snippet for it in out.items)
    assert any("0.680" in it.snippet for it in out.items)


def test_live_pipeline_fault_isolation_cheap_compression_and_evidence_flag(tmp_path: Path):
    q = SanitizedQuestion(
        post_id=99040,
        question_id=99041,
        title="Will Bitcoin exceed $100,000?",
        type="binary",
    )

    class HangingConnector:
        name = "hanging_source"
        category = "general_news_search"
        time_cutoff_status = "verified_time_cutoff"

        async def fetch(self, *args: Any, **kwargs: Any) -> ConnectorOutput:
            await asyncio.sleep(5.0)
            raise AssertionError("Should have timed out")

    class CrashingConnector:
        name = "crashing_source"
        category = "prediction_market_anchor"
        time_cutoff_status = "verified_time_cutoff"

        async def fetch(self, *args: Any, **kwargs: Any) -> ConnectorOutput:
            raise RuntimeError("Upstream 502 exploded")

    class GoodConnector:
        name = "good_live_source"
        category = "historical_finance_macro"
        time_cutoff_status = "verified_time_cutoff"

        async def fetch(self, *args: Any, **kwargs: Any) -> ConnectorOutput:
            return ConnectorOutput(
                status=SourceStatus(
                    source_name=self.name,
                    category=self.category,
                    time_cutoff_status=self.time_cutoff_status,
                    status="fetched",
                    item_count=1,
                    note="OK",
                ),
                items=[
                    EvidenceItem(
                        source_name=self.name,
                        category=self.category,
                        title="Live BTC Quote",
                        published_at=datetime.now(timezone.utc).isoformat(),
                        cutoff_verified=True,
                        time_cutoff_status="verified_time_cutoff",
                        snippet="Current BTC price=$98,500 | 14d range=[$92,000, $100,500].",
                    )
                ],
            )

    seen_models: list[str] = []

    class RecordingMockLLM(MockLLMClient):
        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            seen_models.append(str(kwargs.get("model") or self.model))
            return await super().acomplete(messages, **kwargs)

    cfg = AppConfig(
        deepseek_api_key="",
        deepseek_model="deepseek-flash",
        strong_model_1="deepseek-v4-pro",
        evidence_cache_dir=tmp_path / "cache",
        live_connector_timeout_seconds=0.1,
    )
    pipe = RetrievalPipeline(
        RecordingMockLLM(),
        cfg,
        connectors=[HangingConnector(), CrashingConnector(), GoodConnector()],  # type: ignore[list-item]
        mode="live",
        connector_timeout_seconds=0.1,
    )
    bundle = asyncio.run(pipe.retrieve_live(q))

    assert bundle.retrieval_mode == "live"
    assert bundle.has_verified_live_evidence is True
    # Compression MUST use cheap DEEPSEEK_MODEL (deepseek-flash)
    assert seen_models == ["deepseek-flash"]
    statuses = {s.source_name: s.status for s in bundle.source_statuses}
    assert statuses["hanging_source"] == "timeout"
    assert statuses["crashing_source"] == "error"
    assert statuses["good_live_source"] == "fetched"
    # Live mode must NOT overwrite backtest evidence cache dir
    assert not (tmp_path / "cache" / "99040.json").exists()


# ---------------------------------------------------------------------------
# 2. Forecaster: Binary-only Python Agent, Humility Shrinkage, Prod Models
# ---------------------------------------------------------------------------


def test_prod_model_resolution_and_ensemble_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ENSEMBLE_MODELS", raising=False)
    cfg = AppConfig(deepseek_api_key="", deepseek_model="deepseek-flash", strong_model_1="deepseek-v4-pro")
    assert resolve_prod_models(cfg) == ["deepseek-v4-pro"]

    monkeypatch.setenv("ENSEMBLE_MODELS", "deepseek-v4-pro,anthropic/claude-3.7-sonnet,openai/o3-mini")
    assert resolve_prod_models(cfg) == [
        "deepseek-v4-pro",
        "anthropic/claude-3.7-sonnet",
        "openai/o3-mini",
    ]


def test_binary_only_python_agent_gating(tmp_path: Path):
    questions = load_sanitized_questions(DATASET_PATH)
    picked = select_diverse_questions(questions, limit=4)
    assert {q.type for q in picked} == {"binary", "numeric", "discrete", "multiple_choice"}

    cfg = AppConfig(
        deepseek_api_key="",
        evidence_cache_dir=tmp_path / "ev",
        enable_binary_py_agent=True,
    )
    ret = RetrievalPipeline(MockLLMClient(), cfg, offline_mode=True, mode="live")
    fc = TwoStageForecaster(
        MockLLMClient(),
        cfg,
        models=["mock-deepseek-v4-pro"],
        samples_per_model=1,
        enable_python_agent=False,
        enable_binary_py_agent=True,
    )

    for q in picked:
        bundle = asyncio.run(ret.retrieve_live(q))
        rec = asyncio.run(fc.aforecast_with_evidence(q, bundle))
        if q.type == "binary":
            assert rec.agent_python_executed is True
        else:
            assert rec.agent_python_executed is False


def test_no_evidence_humility_shrinkage_binary_and_mc_only():
    q_bin = SanitizedQuestion(post_id=1, question_id=1, title="Bin?", type="binary")
    q_mc = SanitizedQuestion(
        post_id=2,
        question_id=2,
        title="MC?",
        type="multiple_choice",
        options=["A", "B", "C", "D"],
    )

    # Binary: raw=0.90 -> 0.75*0.90 + 0.25*0.50 = 0.80
    warns: list[str] = []
    out_bin, shrunk = apply_no_evidence_humility_shrinkage(
        q_bin,
        BinaryPrediction(probability=0.90, raw_probability=0.90, reasoning="confident"),
        prob_min=0.03,
        prob_max=0.97,
        warnings=warns,
    )
    assert shrunk is True
    assert isinstance(out_bin, BinaryPrediction)
    assert out_bin.probability == pytest.approx(0.80, abs=1e-6)

    # Binary extreme: raw=0.99 -> 0.75*0.99 + 0.25*0.50 = 0.8675 (within [0.03, 0.97])
    out_bin_ext, _ = apply_no_evidence_humility_shrinkage(
        q_bin,
        BinaryPrediction(probability=0.97, raw_probability=0.99, reasoning="extreme"),
        prob_min=0.03,
        prob_max=0.97,
        warnings=[],
    )
    assert isinstance(out_bin_ext, BinaryPrediction)
    assert out_bin_ext.probability == pytest.approx(0.8675, abs=1e-6)

    # MC: 4 options, raw={A: 0.80, B: 0.10, C: 0.05, D: 0.05}, uniform=0.25
    # Expected: A=0.6625, B=0.1375, C=0.10, D=0.10
    mc_warns: list[str] = []
    raw_mc = {"A": 0.80, "B": 0.10, "C": 0.05, "D": 0.05}
    out_mc, shrunk_mc = apply_no_evidence_humility_shrinkage(
        q_mc,
        MultipleChoicePrediction(probabilities=raw_mc, raw_probabilities=raw_mc, reasoning="mc"),
        prob_min=0.03,
        prob_max=0.97,
        warnings=mc_warns,
    )
    assert shrunk_mc is True
    assert isinstance(out_mc, MultipleChoicePrediction)
    assert out_mc.probabilities["A"] == pytest.approx(0.6625, abs=1e-5)
    assert out_mc.probabilities["B"] == pytest.approx(0.1375, abs=1e-5)
    assert out_mc.probabilities["C"] == pytest.approx(0.10, abs=1e-5)
    assert out_mc.probabilities["D"] == pytest.approx(0.10, abs=1e-5)
    assert sum(out_mc.probabilities.values()) == pytest.approx(1.0, abs=1e-5)

    # End-to-end check: when has_verified_live_evidence=True -> NO humility shrinkage;
    # when has_verified_live_evidence=False -> humility shrinkage IS applied.
    class Fixed90LLM(MockLLMClient):
        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            prompt = "\n".join(m["content"] for m in messages)
            if "AGENT_MODE: python_verification" in prompt:
                return await super().acomplete(messages, **kwargs)
            if "STAGE_MODE: evidence_update" in prompt:
                return LLMResponse(
                    content=json.dumps({"reasoning": "Strong view", "probability": 0.90}),
                    model=self.model,
                    usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                )
            return await super().acomplete(messages, **kwargs)

    cfg = AppConfig(deepseek_api_key="", enable_binary_py_agent=False)
    fc = TwoStageForecaster(Fixed90LLM(), cfg, models=["mock-v4-pro"], samples_per_model=1)

    summary = StructuredFactSummary(domain="general", compressed_summary="Summary.")
    bundle_no_ev = EvidenceBundle(
        post_id=1,
        question_id=1,
        title="Bin?",
        question_type="binary",
        retrieval_mode="live",
        has_verified_live_evidence=False,
        domain="general",
        summary=summary,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    bundle_with_ev = bundle_no_ev.model_copy(update={"has_verified_live_evidence": True})

    rec_no_ev = asyncio.run(fc.aforecast_with_evidence(q_bin, bundle_no_ev))
    rec_with_ev = asyncio.run(fc.aforecast_with_evidence(q_bin, bundle_with_ev))

    assert rec_no_ev.humility_shrunk is True
    assert isinstance(rec_no_ev.prediction, BinaryPrediction)
    assert rec_no_ev.prediction.probability == pytest.approx(0.80, abs=1e-5)

    assert rec_with_ev.humility_shrunk is False
    assert isinstance(rec_with_ev.prediction, BinaryPrediction)
    assert rec_with_ev.prediction.probability == pytest.approx(0.90, abs=1e-5)


def test_normalize_metaculus_api_post_strips_cp_and_keeps_discrete_range():
    raw_post = {
        "id": 55501,
        "slug": "test-discrete-post",
        "title": "How many events?",
        "open_time": "2026-12-20T00:00:00Z",
        "scheduled_close_time": "2027-01-15T00:00:00Z",
        "status": "open",
        "question": {
            "id": 55502,
            "type": "discrete",
            "description": "Background text",
            "resolution_criteria": "Criteria text",
            "fine_print": "",
            "unit": "events",
            "open_lower_bound": True,
            "open_upper_bound": False,
            "inbound_outcome_count": 10,
            "scaling": {
                "range_min": -0.5,
                "range_max": 9.5,
                "continuous_range": [-0.5 + i for i in range(11)],
                "inbound_outcome_count": 10,
            },
            "aggregations": {"recency_weighted": {"latest": {"centers": [0.77]}}},
            "community_prediction": {"full": {"q2": 0.77}},
            "resolution": None,
        },
    }
    sq = normalize_metaculus_api_post(raw_post)
    assert sq is not None
    assert sq.post_id == 55501
    assert sq.question_id == 55502
    assert sq.type == "discrete"
    assert len(sq.scaling.continuous_range or []) == 11
    dumped = sq.model_dump()
    assert "aggregations" not in dumped
    assert "community_prediction" not in dumped
    assert "resolution" not in dumped


# ---------------------------------------------------------------------------
# 3. Tavily Fallback + AskNews Parallel + Submission Idempotency & State-Check
# ---------------------------------------------------------------------------


def test_tavily_only_and_parallel_with_asknews_and_live_evidence_flag(tmp_path: Path):
    q = SanitizedQuestion(
        post_id=99050,
        question_id=99051,
        title="Will global lithium prices rebound this quarter?",
        type="binary",
    )

    called_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        called_hosts.append(request.url.host)
        if "api.tavily.com/search" in url:
            body = json.loads(request.content.decode("utf-8"))
            assert "metaculus.com" in body.get("exclude_domains", [])
            return httpx.Response(
                200,
                json={
                    "answer": "Recent spot lithium carbonate prices stabilized near $11,000/ton across Asian exchanges.",
                    "results": [
                        {
                            "title": "Lithium prices stabilize in recent trading",
                            "url": "https://news.example.com/lithium-update",
                            "content": "Analysts report lithium carbonate futures rose 4% over the past 72 hours.",
                            "published_date": "2026-12-24",
                            "score": 0.91,
                        },
                        {
                            "title": "Metaculus mirror should be filtered",
                            "url": "https://www.metaculus.com/questions/99050/",
                            "content": "Community prediction leaked text",
                        },
                    ],
                },
            )
        if "auth.asknews.app" in url:
            return httpx.Response(200, json={"access_token": "tok"})
        if "api.asknews.app" in url:
            return httpx.Response(
                200,
                json={
                    "as_dicts": [
                        {
                            "eng_title": "AskNews: Mining supply tightens",
                            "article_url": "https://news.example.com/mining-supply",
                            "summary": "Several Australian producers announced temporary output cuts.",
                            "pub_date": 1766600000,
                        }
                    ]
                },
            )
        return httpx.Response(404)

    # Case A: Tavily ONLY -> runs Tavily, skips AskNews, sets has_verified_live_evidence=True
    async def _run_tavily_only() -> EvidenceBundle:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            conn = GeneralNewsSearchConnector(tavily_api_key="tvly-test", http_client=client)
            pipe = RetrievalPipeline(
                MockLLMClient(),
                AppConfig(deepseek_api_key="", evidence_cache_dir=tmp_path / "c1"),
                connectors=[conn],
                mode="live",
            )
            return await pipe.retrieve_live(q)

    called_hosts.clear()
    b_tav = asyncio.run(_run_tavily_only())
    assert b_tav.has_verified_live_evidence is True
    assert "api.tavily.com" in called_hosts
    assert "api.asknews.app" not in called_hosts
    assert all("metaculus.com" not in (it.url or "") for it in b_tav.items)
    assert any(it.source_name == "tavily_live_search" for it in b_tav.items)

    # Case B: BOTH AskNews + Tavily -> runs BOTH in parallel
    async def _run_both() -> ConnectorOutput:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            conn = GeneralNewsSearchConnector(
                asknews_client_id="cid",
                asknews_client_secret="csec",
                tavily_api_key="tvly-test",
                http_client=client,
            )
            return await conn.fetch(
                q,
                domain="energy_commodities",
                official_urls=[],
                cutoff_utc=None,
                strict_no_leakage=False,
                offline_mode=False,
                mode="live",
            )

    called_hosts.clear()
    out_both = asyncio.run(_run_both())
    assert "api.tavily.com" in called_hosts
    assert "api.asknews.app" in called_hosts
    sources = {it.source_name for it in out_both.items}
    assert "tavily_live_search" in sources
    assert "asknews_live_72h" in sources


def test_metaculus_adapter_pre_validation_and_disconnect_state_recovery():
    from src.cdf import _standardize_cdf
    from src.metaculus_adapter import MetaculusAdapter

    q_disc = SanitizedQuestion(
        post_id=47238,
        question_id=47484,
        title="Discrete 17-point question",
        type="discrete",
        open_lower_bound=False,
        open_upper_bound=False,
        inbound_outcome_count=16,
        scaling=ScalingSpec(
            range_min=-0.5,
            range_max=15.5,
            open_lower_bound=False,
            open_upper_bound=False,
            inbound_outcome_count=16,
            continuous_range=[-0.5 + i for i in range(17)],
        ),
    )

    # 1. Wrong CDF length (201 instead of 17) must be rejected before POSTing!
    adapter_check = MetaculusAdapter(token="tok", dry_run=True)
    bad_pred = DiscretePrediction(
        quantiles={"0.5": 5.0},
        cdf=_standardize_cdf([i / 200.0 for i in range(201)], open_lower_bound=False, open_upper_bound=False, target_len=201),
        inbound_outcome_count=16,
        reasoning="Wrong length",
    )
    with pytest.raises(ValueError, match="Expected length 17, got 201"):
        adapter_check.submit_forecast(
            post_id=q_disc.post_id,
            question_id=q_disc.question_id,
            prediction=bad_pred,
            question=q_disc,
        )

    # 2. Disconnect recovery: forecast POST raises ReadTimeout AFTER server actually persisted it;
    # adapter checks server state, skips duplicate forecast POST, and still posts private comment!
    state = {"forecast_saved": False, "comment_saved": False, "forecast_posts": 0, "comment_posts": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "GET" and f"/posts/{q_disc.post_id}/" in url:
            latest = {"end_time": None} if state["forecast_saved"] else None
            return httpx.Response(
                200,
                json={"id": q_disc.post_id, "question": {"id": q_disc.question_id, "my_forecasts": {"latest": latest}}},
            )
        if request.method == "GET" and "/users/me/" in url:
            return httpx.Response(200, json={"id": 777})
        if request.method == "GET" and "/comments/" in url:
            results = [{"is_private": True, "author": {"id": 777}}] if state["comment_saved"] else []
            return httpx.Response(200, json={"results": results})
        if request.method == "POST" and "/questions/forecast/" in url:
            state["forecast_posts"] += 1
            state["forecast_saved"] = True
            # Simulate network drop right after server committed!
            raise httpx.ReadTimeout("Connection reset after commit")
        if request.method == "POST" and "/comments/create/" in url:
            body = json.loads(request.content.decode("utf-8"))
            assert body["is_private"] is True
            state["comment_posts"] += 1
            state["comment_saved"] = True
            return httpx.Response(201, json={"id": 1001, "is_private": True})
        return httpx.Response(404)

    good_pred = DiscretePrediction(
        quantiles={"0.1": 1.0, "0.5": 5.0, "0.9": 10.0},
        cdf=_standardize_cdf([i / 16.0 for i in range(17)], open_lower_bound=False, open_upper_bound=False, target_len=17),
        inbound_outcome_count=16,
        reasoning="Valid 17-pt discrete forecast",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter_live = MetaculusAdapter(token="tok", dry_run=False, http_client=client)
        receipt = adapter_live.submit_forecast(
            post_id=q_disc.post_id,
            question_id=q_disc.question_id,
            prediction=good_pred,
            question=q_disc,
            retry_delay_seconds=0.0,
        )
        assert receipt.submitted is True
        assert receipt.forecast_submitted is True
        assert receipt.comment_submitted is True
        assert receipt.is_private_comment is True
        assert state["forecast_posts"] == 1  # NOT double-posted!
        assert state["comment_posts"] == 1   # Private comment still posted!

        # 3. Second call is idempotently skipped!
        receipt2 = adapter_live.submit_forecast(
            post_id=q_disc.post_id,
            question_id=q_disc.question_id,
            prediction=good_pred,
            question=q_disc,
            retry_delay_seconds=0.0,
        )
        assert receipt2.skipped_duplicate is True
        assert receipt2.submitted is False
        assert state["forecast_posts"] == 1
        assert state["comment_posts"] == 1


def test_run_live_tournament_idempotent_rerun_counters():
    from src.metaculus_adapter import MetaculusAdapter
    from src.run_live import OpenQuestionEntry, run_live_tournament_async

    questions = select_diverse_questions(load_sanitized_questions(DATASET_PATH), limit=3)
    submitted_qids: set[int] = set()
    llm_calls = {"n": 0}

    class CountingMockLLM(MockLLMClient):
        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            llm_calls["n"] += 1
            return await super().acomplete(messages, **kwargs)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "GET" and "/posts/" in url:
            pid = int(url.rstrip("/").split("/")[-1])
            q = next(x for x in questions if x.post_id == pid)
            latest = {"end_time": None} if q.question_id in submitted_qids else None
            return httpx.Response(200, json={"id": pid, "question": {"id": q.question_id, "my_forecasts": {"latest": latest}}})
        if request.method == "POST" and "/questions/forecast/" in url:
            body = json.loads(request.content.decode("utf-8"))
            submitted_qids.add(int(body[0]["question"]))
            return httpx.Response(201, json={"ok": True})
        if request.method == "POST" and "/comments/create/" in url:
            return httpx.Response(201, json={"id": 999, "is_private": True})
        return httpx.Response(200, json={"results": []})

    cfg = AppConfig(deepseek_api_key="", metaculus_token="tok-live", max_concurrency=3)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = MetaculusAdapter(token="tok-live", dry_run=False, http_client=client)

        # Run 1: all 3 unforecasted -> submitted_ok == 3, already_forecasted == 0
        entries1 = [OpenQuestionEntry(question=q, already_forecasted=False) for q in questions]
        s1 = asyncio.run(
            run_live_tournament_async(
                cfg,
                mode="live",
                dry_run=False,
                tournament="bot-testing-area",
                max_questions=3,
                mock_mode=True,
                entries_override=entries1,
                llm_client=CountingMockLLM(),
                adapter=adapter,
            )
        )
        assert s1.scanned == 3
        assert s1.already_forecasted == 0
        assert s1.submitted_ok == 3
        assert s1.failed == 0
        calls_after_run1 = llm_calls["n"]
        assert calls_after_run1 > 0

        # Run 2: same 3 questions -> all skipped before LLM calls!
        entries2 = [OpenQuestionEntry(question=q, already_forecasted=True) for q in questions]
        s2 = asyncio.run(
            run_live_tournament_async(
                cfg,
                mode="live",
                dry_run=False,
                tournament="bot-testing-area",
                max_questions=3,
                mock_mode=True,
                entries_override=entries2,
                llm_client=CountingMockLLM(),
                adapter=adapter,
            )
        )
        assert s2.scanned == 3
        assert s2.already_forecasted == 3
        assert s2.submitted_ok == 0
        assert s2.failed == 0
        assert llm_calls["n"] == calls_after_run1

