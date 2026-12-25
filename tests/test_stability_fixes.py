"""Regression & unit tests for Step 1 stability and compliance fixes:
1. Dynamic CDF length (no hardcoded 201) + evaluator length assertion.
2. Hard LLM request timeout (default 180s), per-question timeout degradation,
   batch concurrency semaphore (default 3), and >100x quantile magnitude retry.
3. FRED 45-day release lag protection for monthly/quarterly macro series.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest

from src.cdf import (
    _standardize_cdf,
    build_continuous_grid,
    quantiles_to_cdf,
    resolve_target_cdf_length,
    validate_cdf,
)
from src.config import AppConfig
from src.evaluator import evaluate_predictions
from src.forecaster import (
    MinimalForecaster,
    TwoStageForecaster,
    check_quantile_magnitude_mismatch,
)
from src.llm_client import LLMError, LLMResponse, MockLLMClient, OpenAICompatibleLLMClient
from src.retrieval import (
    FRED_RELEASE_LAG_DAYS,
    HistoricalFinanceMacroConnector,
    RetrievalPipeline,
    compute_fred_effective_cutoff,
    enforce_time_cutoff,
    parse_utc_datetime,
)
from src.run_stage1 import load_sanitized_questions
from src.schemas import (
    DiscretePrediction,
    EvidenceItem,
    NumericPrediction,
    PredictionRecord,
    ScalingSpec,
    TokenUsage,
)

DATASET_PATH = Path(__file__).resolve().parent.parent / "futureeval_summer2026_20q.json"


# ---------------------------------------------------------------------------
# 1. Dynamic CDF length & Evaluator enforcement
# ---------------------------------------------------------------------------


def test_dynamic_cdf_length_across_all_8_benchmark_questions():
    questions = load_sanitized_questions(DATASET_PATH)
    cont = [q for q in questions if q.type in ("numeric", "discrete")]
    assert len(cont) == 8

    cfg = AppConfig(deepseek_api_key="")
    fc = MinimalForecaster(MockLLMClient(), cfg)
    lengths: dict[int, int] = {}

    for q in cont:
        expected_len = resolve_target_cdf_length(q)
        rec = fc.forecast(q)
        assert isinstance(rec.prediction, (NumericPrediction, DiscretePrediction))
        cdf = rec.prediction.cdf
        lengths[q.post_id] = len(cdf)
        assert len(cdf) == expected_len
        ok, errs = validate_cdf(
            cdf,
            open_lower_bound=q.open_lower_bound,
            open_upper_bound=q.open_upper_bound,
            expected_len=expected_len,
        )
        assert ok, f"post_id={q.post_id} failed CDF validation: {errs}"
        max_step = max(cdf[i + 1] - cdf[i] for i in range(len(cdf) - 1))
        assert max_step <= 0.20 + 1e-9

    assert lengths[45069] == 72
    assert lengths[45066] == 97
    assert lengths[45206] == 201
    for q in cont:
        if q.type == "numeric":
            assert lengths[q.post_id] == 201


def test_resolve_target_cdf_length_fallback_rules():
    # Priority 1: continuous_range length
    assert resolve_target_cdf_length({"scaling": {"continuous_range": [1.0, 2.0, 3.0, 4.0]}}) == 4
    # Priority 2: inbound_outcome_count + 1
    assert resolve_target_cdf_length({"inbound_outcome_count": 71, "scaling": {}}) == 72
    assert resolve_target_cdf_length({"scaling": {"inbound_outcome_count": 96}}) == 97
    # Default fallback: 200 + 1 = 201
    assert resolve_target_cdf_length({"scaling": {}}) == 201

    # DiscretePrediction schema accepts non-201 dynamic length (e.g. 72)
    cdf_72 = _standardize_cdf([i / 71.0 for i in range(72)], open_lower_bound=True, open_upper_bound=True, target_len=72)
    pred = DiscretePrediction(
        quantiles={"0.1": 570.0, "0.5": 595.0, "0.9": 620.0},
        cdf=cdf_72,
        inbound_outcome_count=71,
        reasoning="Valid 72-point discrete CDF.",
    )
    assert len(pred.cdf) == 72


def test_quantiles_to_cdf_interpolates_on_continuous_range_with_boundary_slopes():
    # Non-uniform / custom continuous_range of length 15
    custom_grid = [0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 25.0, 35.0, 50.0, 70.0, 90.0, 110.0, 140.0]
    scaling = ScalingSpec(
        range_min=0.0,
        range_max=140.0,
        open_lower_bound=False,
        open_upper_bound=True,
        continuous_range=custom_grid,
    )
    assert build_continuous_grid(scaling) == custom_grid
    cdf, _ = quantiles_to_cdf(
        {0.1: 3.0, 0.5: 18.0, 0.9: 70.0},
        scaling=scaling,
        open_lower_bound=False,
        open_upper_bound=True,
    )
    assert len(cdf) == 15
    ok, errs = validate_cdf(cdf, open_lower_bound=False, open_upper_bound=True, expected_len=15)
    assert ok, errs
    assert cdf[0] == 0.0
    assert cdf[-1] <= 0.999
    assert cdf[1] - cdf[0] >= 5e-5
    assert cdf[-1] - cdf[-2] >= 5e-5


def test_evaluator_asserts_exact_target_cdf_length(tmp_path: Path):
    questions = load_sanitized_questions(DATASET_PATH)
    q_45069 = next(q for q in questions if q.post_id == 45069)  # expected len 72

    # Build a valid 72-point prediction -> evaluation must succeed
    fc = MinimalForecaster(MockLLMClient(), AppConfig(deepseek_api_key=""))
    valid_rec = fc.forecast(q_45069)
    assert isinstance(valid_rec.prediction, DiscretePrediction)
    assert len(valid_rec.prediction.cdf) == 72

    valid_path = tmp_path / "valid_preds.jsonl"
    valid_path.write_text(valid_rec.model_dump_json() + "\n", encoding="utf-8")
    report = evaluate_predictions(valid_path, dataset_path=DATASET_PATH, evidence_dir=None)
    assert report.total_evaluated == 1
    assert report.per_question[0].post_id == 45069

    # Now write a wrong-length 201-point CDF for #45069 -> evaluator must reject it
    wrong_cdf_201 = _standardize_cdf(
        [i / 200.0 for i in range(201)],
        open_lower_bound=q_45069.open_lower_bound,
        open_upper_bound=q_45069.open_upper_bound,
        target_len=201,
    )
    bad_rec = PredictionRecord(
        post_id=q_45069.post_id,
        question_id=q_45069.question_id,
        title=q_45069.title,
        question_type="discrete",
        prediction=DiscretePrediction(
            quantiles=valid_rec.prediction.quantiles,
            cdf=wrong_cdf_201,
            inbound_outcome_count=q_45069.inbound_outcome_count,
            reasoning="Wrong 201-point CDF for a 72-point discrete question.",
        ),
        model="mock",
        latency_seconds=0.01,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )
    bad_path = tmp_path / "bad_preds.jsonl"
    bad_path.write_text(bad_rec.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 72, got 201"):
        evaluate_predictions(bad_path, dataset_path=DATASET_PATH, evidence_dir=None)


# ---------------------------------------------------------------------------
# 2. Timeout, Concurrency Semaphore, and Magnitude Interception + 1-time Retry
# ---------------------------------------------------------------------------


def test_default_config_timeout_and_concurrency():
    cfg = AppConfig(deepseek_api_key="")
    assert cfg.timeout_seconds == 180.0
    assert cfg.max_concurrency == 3


def test_llm_client_hard_timeout_stops_hanging_request():
    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5.0)
        return httpx.Response(200, json={})

    cfg = AppConfig(
        deepseek_api_key="test-key",
        deepseek_base_url="https://mock.local/v1",
        timeout_seconds=0.15,
        max_retries=3,
        retry_base_delay=0.0,
    )
    client = OpenAICompatibleLLMClient(cfg)
    client._async_client = httpx.AsyncClient(transport=httpx.MockTransport(slow_handler))

    started = time.perf_counter()
    with pytest.raises(LLMError, match="timeout"):
        asyncio.run(client.acomplete([{"role": "user", "content": "hi"}], timeout_seconds=0.15))
    elapsed = time.perf_counter() - started
    asyncio.run(client.aclose())
    # Must fail fast near 0.15s, NOT multiply across 4 retries!
    assert elapsed < 1.0


def test_forecaster_timeout_graceful_degradation_skips_retries():
    class HangingLLM:
        model = "hanging-model"

        def __init__(self) -> None:
            self.calls = 0

        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            await asyncio.sleep(2.0)
            return LLMResponse(content='{"reasoning":"late","probability":0.5}', model=self.model)

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            raise NotImplementedError

    questions = load_sanitized_questions(DATASET_PATH)
    q_bin = next(q for q in questions if q.type == "binary")
    cfg = AppConfig(deepseek_api_key="", timeout_seconds=0.08, question_timeout_seconds=0.12)
    hanging = HangingLLM()
    fc = MinimalForecaster(hanging, cfg)

    started = time.perf_counter()
    rec = asyncio.run(fc.aforecast(q_bin))
    elapsed = time.perf_counter() - started

    assert elapsed < 0.8
    assert rec.llm_succeeded is False
    assert rec.parse_method == "prior_fallback"
    assert hanging.calls == 1
    assert any("TimeoutError" in w or "failed" in w for w in rec.warnings)


def test_two_stage_question_timeout_skips_remaining_members_gracefully(tmp_path: Path):
    class SlowSecondMemberLLM:
        model = "slow-second"

        def __init__(self) -> None:
            self.calls = 0

        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            await asyncio.sleep(0.08)
            return LLMResponse(
                content='{"reference_class":"test","reasoning":"ok","probability":0.62}',
                model=self.model,
                usage=TokenUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            raise NotImplementedError

    questions = load_sanitized_questions(DATASET_PATH)
    q_bin = next(q for q in questions if q.type == "binary")
    cfg = AppConfig(
        deepseek_api_key="",
        evidence_cache_dir=tmp_path / "ev",
        timeout_seconds=0.5,
        question_timeout_seconds=0.18,
    )
    ret = RetrievalPipeline(MockLLMClient(), cfg, offline_mode=True)
    bundle, _, _ = asyncio.run(ret.build_or_load_bundle(q_bin))

    llm = SlowSecondMemberLLM()
    # 3 samples requested, but budget (0.18s) fits only member #1 (2 calls * 0.08s = 0.16s).
    fc = TwoStageForecaster(
        llm,
        cfg,
        models=["slow-second"],
        samples_per_model=3,
        timeout_seconds=0.5,
        question_timeout_seconds=0.18,
        enable_binary_py_agent=False,
    )
    rec = asyncio.run(fc.aforecast_with_evidence(q_bin, bundle))
    assert rec.llm_succeeded is True
    assert len(rec.ensemble_members) < 3
    assert any("timeout budget" in w.lower() for w in rec.warnings)


def test_batch_concurrency_semaphore_respects_default_and_custom_limit():
    class ConcurrencyTrackerLLM:
        model = "tracker-model"

        def __init__(self) -> None:
            self.active = 0
            self.peak_active = 0

        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            try:
                await asyncio.sleep(0.05)
                return LLMResponse(
                    content='{"reasoning":"ok","probability":0.55}',
                    model=self.model,
                    usage=TokenUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
                )
            finally:
                self.active -= 1

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            raise NotImplementedError

    questions = load_sanitized_questions(DATASET_PATH)
    bin_qs = [q for q in questions if q.type == "binary"][:8]
    assert len(bin_qs) == 8

    # Default concurrency = 3
    tracker_default = ConcurrencyTrackerLLM()
    cfg_default = AppConfig(deepseek_api_key="")
    assert cfg_default.max_concurrency == 3
    fc_default = MinimalForecaster(tracker_default, cfg_default)
    recs_default = asyncio.run(fc_default.aforecast_batch(bin_qs))
    assert len(recs_default) == 8
    assert [r.question_id for r in recs_default] == [q.question_id for q in bin_qs]
    assert tracker_default.peak_active == 3

    # Custom concurrency = 2
    tracker_custom = ConcurrencyTrackerLLM()
    fc_custom = MinimalForecaster(tracker_custom, AppConfig(deepseek_api_key="", max_concurrency=2))
    recs_custom = asyncio.run(fc_custom.aforecast_batch(bin_qs))
    assert len(recs_custom) == 8
    assert tracker_custom.peak_active == 2


def test_magnitude_mismatch_detection_and_one_time_retry():
    questions = load_sanitized_questions(DATASET_PATH)
    q_jobs = next(q for q in questions if q.post_id == 45206)  # [-49500, 150500]
    q_box = next(q for q in questions if q.post_id == 45091)   # [750_000_000, 1_050_000_000]

    # Unit check: -150 instead of -150,000 is >100x off -> caught
    msg_jobs = check_quantile_magnitude_mismatch(
        {0.1: -150, 0.2: -100, 0.5: 50, 0.8: 120, 0.9: 150},
        q_jobs.scaling,
    )
    assert msg_jobs is not None

    # Unit check: 800-1000 (millions omitted) vs [750e6, 1050e6] -> caught
    msg_box = check_quantile_magnitude_mismatch(
        {0.1: 800, 0.5: 900, 0.9: 1000},
        q_box.scaling,
    )
    assert msg_box is not None

    # Valid raw-scale quantiles -> NOT flagged
    assert (
        check_quantile_magnitude_mismatch(
            {0.1: -20000, 0.5: 55000, 0.9: 130000},
            q_jobs.scaling,
        )
        is None
    )
    assert (
        check_quantile_magnitude_mismatch(
            {0.1: 800_000_000, 0.5: 900_000_000, 0.9: 1_000_000_000},
            q_box.scaling,
        )
        is None
    )

    # End-to-end MinimalForecaster retry test: 1st call returns -150..150, 2nd call fixes to -30000..130000
    class ScaleBuggyLLM:
        model = "scale-buggy"

        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            self.prompts.append(messages[-1]["content"])
            if len(self.prompts) == 1:
                body = {
                    "reasoning": "Accidentally expressed in thousands.",
                    "quantiles": {"0.1": -150, "0.2": -80, "0.4": 10, "0.5": 50, "0.6": 80, "0.8": 120, "0.9": 150},
                }
            else:
                body = {
                    "reasoning": "Corrected to raw job counts.",
                    "quantiles": {
                        "0.1": -30000,
                        "0.2": 0,
                        "0.4": 40000,
                        "0.5": 60000,
                        "0.6": 80000,
                        "0.8": 110000,
                        "0.9": 135000,
                    },
                }
            return LLMResponse(
                content=json.dumps(body),
                model=self.model,
                usage=TokenUsage(prompt_tokens=20, completion_tokens=20, total_tokens=40),
            )

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            return asyncio.run(self.acomplete(messages, **kwargs))

    buggy_llm = ScaleBuggyLLM()
    fc = MinimalForecaster(buggy_llm, AppConfig(deepseek_api_key=""))
    rec = asyncio.run(fc.aforecast(q_jobs))

    assert len(buggy_llm.prompts) == 2
    assert "请检查单位与原始量级" in buggy_llm.prompts[1]
    assert isinstance(rec.prediction, DiscretePrediction)
    assert rec.prediction.quantiles["0.5"] == pytest.approx(60000.0)
    assert len(rec.prediction.cdf) == 201
    assert rec.retries >= 1
    assert any("Magnitude mismatch intercepted" in w for w in rec.warnings)


def test_magnitude_retry_caps_at_one_retry_in_two_stage(tmp_path: Path):
    questions = load_sanitized_questions(DATASET_PATH)
    q_jobs = next(q for q in questions if q.post_id == 45206)

    class AlwaysWrongScaleLLM:
        model = "always-wrong-scale"

        def __init__(self) -> None:
            self.stage2b_prompts: list[str] = []

        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            content = messages[-1]["content"]
            if "STAGE_MODE: evidence_update" in content:
                self.stage2b_prompts.append(content)
            body = {
                "reference_class": "US jobs",
                "reasoning": "Wrong thousands scale",
                "quantiles": {"0.1": -150, "0.2": -100, "0.4": -20, "0.5": 30, "0.6": 60, "0.8": 100, "0.9": 140},
            }
            return LLMResponse(content=json.dumps(body), model=self.model)

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            raise NotImplementedError

    cfg = AppConfig(deepseek_api_key="", evidence_cache_dir=tmp_path / "ev")
    ret = RetrievalPipeline(MockLLMClient(), cfg, offline_mode=True)
    bundle, _, _ = asyncio.run(ret.build_or_load_bundle(q_jobs))

    llm = AlwaysWrongScaleLLM()
    fc = TwoStageForecaster(llm, cfg, models=["always-wrong-scale"], samples_per_model=1)
    rec = asyncio.run(fc.aforecast_with_evidence(q_jobs, bundle))

    # Exactly 1 initial Stage 2B call + 1 magnitude retry = 2 Stage 2B calls (never infinite).
    assert len(llm.stage2b_prompts) == 2
    assert "请检查单位与原始量级" in llm.stage2b_prompts[1]
    assert isinstance(rec.prediction, DiscretePrediction)
    assert len(rec.prediction.cdf) == 201


# ---------------------------------------------------------------------------
# 3. FRED Monthly/Quarterly Release-Lag Anti-Leakage Protection (45 days)
# ---------------------------------------------------------------------------


def test_fred_45_day_release_lag_prevents_45206_lookahead_leakage():
    questions = load_sanitized_questions(DATASET_PATH)
    q_jobs = next(q for q in questions if q.post_id == 45206)
    cutoff_utc = parse_utc_datetime(q_jobs.scheduled_close_time)
    assert cutoff_utc == datetime(2026, 8, 17, 18, 0, tzinfo=timezone.utc)

    # Monthly series effective cutoff must be scheduled_close_time - 45 days (2026-07-03T18:00:00Z).
    eff_monthly = compute_fred_effective_cutoff(cutoff_utc, "monthly", strict_no_leakage=True)
    assert eff_monthly == cutoff_utc - timedelta(days=FRED_RELEASE_LAG_DAYS)
    assert eff_monthly.date().isoformat() == "2026-07-03"

    # Quarterly series also enforces 45-day release lag.
    eff_quarterly = compute_fred_effective_cutoff(cutoff_utc, "quarterly", strict_no_leakage=True)
    assert eff_quarterly == cutoff_utc - timedelta(days=45)

    # Daily market series keeps 1-day cutoff.
    eff_daily = compute_fred_effective_cutoff(cutoff_utc, "daily", strict_no_leakage=True)
    assert eff_daily == cutoff_utc - timedelta(days=1)

    # Mock FRED CSV response containing BOTH safe 2026-07-01 and leaked 2026-08-01 observations.
    fake_payems_csv = (
        "observation_date,PAYEMS\n"
        "2026-05-01,158861\n"
        "2026-06-01,158892\n"
        "2026-07-01,158882\n"
        "2026-08-01,159068\n"
    )
    fake_unrate_csv = (
        "observation_date,UNRATE\n"
        "2026-06-01,4.2\n"
        "2026-07-01,4.1\n"
        "2026-08-01,4.1\n"
    )
    requested_urls: list[str] = []

    def fred_handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if "id=PAYEMS" in str(request.url):
            return httpx.Response(200, text=fake_payems_csv)
        if "id=UNRATE" in str(request.url):
            return httpx.Response(200, text=fake_unrate_csv)
        return httpx.Response(404, text="not found")

    async def _run() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fred_handler)) as client:
            connector = HistoricalFinanceMacroConnector(http_client=client)
            return await connector.fetch(
                q_jobs,
                domain="macroeconomics",
                official_urls=[],
                cutoff_utc=cutoff_utc,
                strict_no_leakage=True,
                offline_mode=False,
            )

    out = asyncio.run(_run())
    assert len(out.items) == 2
    assert all("coed=2026-07-03" in u for u in requested_urls)

    for item in out.items:
        # 2026-08-01 MUST NOT appear anywhere in snippet or published_at!
        assert "2026-08-01" not in item.snippet
        assert "159068" not in item.snippet
        assert "+186000" not in item.snippet
        assert item.published_at == "2026-07-01T00:00:00+00:00"
        assert item.metadata["release_lag_days"] == 45

    # Defense-in-depth: enforce_time_cutoff must also drop a leaked 2026-08-01 monthly FRED item.
    leaked_item = EvidenceItem(
        source_name="historical_finance_macro_fred",
        category="historical_finance_macro",
        title="FRED PAYEMS: US Total Nonfarm Payrolls (Thousands of Persons, Monthly)",
        published_at="2026-08-01T00:00:00+00:00",
        cutoff_verified=True,
        time_cutoff_status="verified_time_cutoff",
        snippet="2026-08-01: 159068",
        metadata={"series_id": "PAYEMS", "frequency": "monthly"},
    )
    kept, warnings = enforce_time_cutoff([leaked_item, out.items[0]], cutoff_utc=cutoff_utc, strict_no_leakage=True)
    assert len(kept) == 1
    assert kept[0].published_at == "2026-07-01T00:00:00+00:00"
    assert len(warnings) == 1
    assert "release-lag 45d" in warnings[0]
