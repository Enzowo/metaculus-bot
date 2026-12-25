"""Unit and end-to-end offline tests for Stage 1 FutureEval bot."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.cdf import _standardize_cdf, quantiles_to_cdf, resample_cdf_for_metaculus, validate_cdf
from src.config import AppConfig
from src.forecaster import MinimalForecaster, normalize_multiple_choice_probs
from src.llm_client import (
    LLMError,
    LLMResponse,
    OpenAICompatibleLLMClient,
    _inspect_payload_for_wrapped_error,
    extract_json_object,
    extract_multiple_choice_fallback,
    extract_probability_fallback,
    extract_quantiles_fallback,
)
from src.metaculus_adapter import MetaculusAdapter
from src.run_stage1 import load_sanitized_questions, run_stage1_async
from src.sanitizer import FORBIDDEN_FIELDS, assert_no_forbidden_fields, sanitize_question
from src.schemas import BinaryPrediction, DiscretePrediction, SanitizedQuestion, ScalingSpec, TokenUsage

DATASET_PATH = Path(__file__).resolve().parent.parent / "futureeval_summer2026_20q.json"


def test_sanitizer_strips_all_forbidden_fields():
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["questions"]
    assert len(raw) == 20
    # Confirm raw dataset actually contains forbidden fields before sanitization.
    assert any(k in raw[0] for k in FORBIDDEN_FIELDS)

    for item in raw:
        sanitized = sanitize_question(item)
        dumped = sanitized.model_dump()
        for forbidden in FORBIDDEN_FIELDS:
            assert forbidden not in dumped
        assert "status" not in dumped
        assert_no_forbidden_fields(sanitized)

    # Attempting to pass forbidden field directly to SanitizedQuestion must fail.
    bad = dict(raw[0])
    with pytest.raises(Exception):
        SanitizedQuestion.model_validate(bad)


def test_standardize_cdf_handles_spikes_nans_percentage_and_bounds():
    # 1. Step function with massive jump (1.0 in one bin) + open bounds
    step_cdf = [0.0] * 100 + [1.0] * 101
    out = _standardize_cdf(step_cdf, open_lower_bound=True, open_upper_bound=True)
    ok, errs = validate_cdf(out, open_lower_bound=True, open_upper_bound=True)
    assert ok, errs

    # 2. Closed lower and closed upper bounds
    out_closed = _standardize_cdf(step_cdf, open_lower_bound=False, open_upper_bound=False)
    ok, errs = validate_cdf(out_closed, open_lower_bound=False, open_upper_bound=False)
    assert ok, errs
    assert out_closed[0] == 0.0
    assert out_closed[-1] == 1.0
    assert out_closed[1] - out_closed[0] >= 5e-5
    assert out_closed[-1] - out_closed[-2] >= 5e-5

    # 3. Mixed bounds (open lower, closed upper — like Q15 discrete)
    out_mixed = _standardize_cdf(step_cdf, open_lower_bound=True, open_upper_bound=False)
    ok, errs = validate_cdf(out_mixed, open_lower_bound=True, open_upper_bound=False)
    assert ok, errs
    assert out_mixed[0] >= 0.001
    assert out_mixed[-1] == 1.0

    # 4. NaN, Inf, percentage scale, wrong length, and non-monotonic dips
    ugly = [math.nan, 5.0, 20.0, 15.0, math.inf, 60.0, 95.0, 100.0]
    warnings: list[str] = []
    out_ugly = _standardize_cdf(ugly, open_lower_bound=True, open_upper_bound=True, warnings_out=warnings)
    ok, errs = validate_cdf(out_ugly, open_lower_bound=True, open_upper_bound=True)
    assert ok, errs
    assert len(warnings) >= 2

    # 5. Single-argument default call compatibility
    out_default = _standardize_cdf([0.5] * 201)
    ok, errs = validate_cdf(out_default, open_lower_bound=True, open_upper_bound=True)
    assert ok, errs


def test_quantiles_to_cdf_and_discrete_resample():
    scaling = ScalingSpec(
        range_min=49.5,
        range_max=145.5,
        nominal_min=50,
        nominal_max=145,
        open_lower_bound=True,
        open_upper_bound=False,
        inbound_outcome_count=96,
    )
    cdf, _ = quantiles_to_cdf(
        {0.1: 75, 0.2: 85, 0.4: 95, 0.5: 100, 0.6: 105, 0.8: 115, 0.9: 125},
        scaling=scaling,
        open_lower_bound=True,
        open_upper_bound=False,
    )
    ok, errs = validate_cdf(cdf, open_lower_bound=True, open_upper_bound=False)
    assert ok, errs

    native = resample_cdf_for_metaculus(cdf, inbound_outcome_count=96, open_lower_bound=True, open_upper_bound=False)
    assert len(native) == 97
    ok_native, errs_native = validate_cdf(
        native,
        open_lower_bound=True,
        open_upper_bound=False,
        expected_len=97,
    )
    assert ok_native, errs_native


def test_http_200_wrapped_error_and_retry_behavior():
    # Rate limit wrapped inside HTTP 200
    err_rl = _inspect_payload_for_wrapped_error(
        {"error": {"code": 429, "message": "Rate limit exceeded"}}
    )
    assert isinstance(err_rl, LLMError) and err_rl.retryable is True

    # Auth error wrapped inside HTTP 200 should not retry
    err_auth = _inspect_payload_for_wrapped_error(
        {"error": {"code": 401, "message": "Invalid API key"}}
    )
    assert isinstance(err_auth, LLMError) and err_auth.retryable is False

    # Simulate 2 failures (HTTP 200 wrapped 429, then HTTP 503) followed by HTTP 200 success
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json={"error": {"code": 429, "message": "rate limit"}})
        if calls["n"] == 2:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "choices": [{"message": {"content": '{"reasoning": "ok", "probability": 0.6}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    cfg = AppConfig(
        deepseek_api_key="test-key",
        deepseek_base_url="https://mock.local/v1",
        deepseek_model="deepseek-flash",
        max_retries=3,
        retry_base_delay=0.0,
    )
    client = OpenAICompatibleLLMClient(cfg)
    client._sync_client = httpx.Client(transport=httpx.MockTransport(handler))
    resp = client.complete([{"role": "user", "content": "hi"}])
    client.close()

    assert calls["n"] == 3
    assert resp.retries == 2
    assert resp.usage.total_tokens == 15


def test_extractors_and_mc_normalization():
    fenced = 'Some thought...\n```json\n{"reasoning": "test", "probability": 0.25,}\n```'
    parsed = extract_json_object(fenced)
    assert parsed is not None and parsed["probability"] == 0.25

    assert extract_probability_fallback("Final Probability: 37.5%") == pytest.approx(0.375)
    mc_fb = extract_multiple_choice_fallback("Texas: 60%\nArizona: 25%\nOther: 15%", ["Texas", "Arizona", "Other"])
    assert mc_fb is not None and mc_fb["Texas"] == pytest.approx(0.6)

    q_fb = extract_quantiles_fallback("P10: 10.5\n50th percentile: 20\nP90: 35.5")
    assert q_fb is not None and q_fb[0.5] == 20.0

    norm = normalize_multiple_choice_probs(
        {"A": 0.99, "B": 0.001, "C": 0.001},
        options=["A", "B", "C"],
        prob_min=0.03,
        prob_max=0.97,
    )
    assert abs(sum(norm.values()) - 1.0) < 1e-6
    assert all(0.03 - 1e-6 <= v <= 0.97 + 1e-6 for v in norm.values())


def test_forecaster_rejects_raw_dict_and_handles_bad_llm_output():
    class GarbageLLM:
        model = "garbage-model"

        async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            return LLMResponse(content="I have no idea, maybe 40%?", model=self.model, usage=TokenUsage())

        def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
            return LLMResponse(content="I have no idea, maybe 40%?", model=self.model, usage=TokenUsage())

    cfg = AppConfig(deepseek_api_key="test-key")
    forecaster = MinimalForecaster(GarbageLLM(), cfg)

    with pytest.raises(TypeError):
        forecaster.forecast({"post_id": 1, "resolution": "yes"})  # type: ignore[arg-type]

    qs = load_sanitized_questions(DATASET_PATH)
    rec = forecaster.forecast(qs[0])
    assert isinstance(rec.prediction, BinaryPrediction)
    assert rec.prediction.probability == pytest.approx(0.4)
    assert rec.parse_method == "regex_fallback"


def test_metaculus_adapter_defaults_to_dry_run_and_private_comment():
    adapter = MetaculusAdapter()
    assert adapter.dry_run is True

    pred = DiscretePrediction(
        quantiles={"0.1": 80, "0.5": 100, "0.9": 120},
        cdf=_standardize_cdf([i / 200 for i in range(201)], open_lower_bound=True, open_upper_bound=False),
        inbound_outcome_count=96,
        reasoning="Test reasoning",
    )
    receipt = adapter.submit_forecast(
        post_id=45066,
        question_id=45215,
        prediction=pred,
        open_lower_bound=True,
        open_upper_bound=False,
    )
    assert receipt.dry_run is True
    assert receipt.submitted is False
    assert receipt.is_private_comment is True
    assert receipt.comment_payload["is_private"] is True
    assert len(receipt.forecast_payload["continuous_cdf"]) == 97


def test_stage1_20q_end_to_end_mock(tmp_path: Path):
    cfg = AppConfig(
        deepseek_api_key="",
        dataset_path=DATASET_PATH,
        output_dir=tmp_path / "stage1_smoke",
        max_concurrency=4,
    )
    records, summary = asyncio.run(run_stage1_async(cfg, mock_mode=True))

    assert summary.total_questions == 20
    assert summary.succeeded == 20
    assert summary.failed == 0
    assert summary.by_type_counts == {
        "binary": 8,
        "discrete": 3,
        "multiple_choice": 4,
        "numeric": 5,
    }
    assert summary.cdf_checked == 8
    assert summary.cdf_passed == 8
    assert summary.multiple_choice_checked == 4
    assert summary.multiple_choice_max_sum_error < 1e-4
    assert summary.all_acceptance_criteria_passed is True
    assert len(records) == 20

    pred_file = cfg.output_dir / "predictions.jsonl"
    summary_file = cfg.output_dir / "summary.json"
    assert pred_file.exists()
    assert summary_file.exists()
    lines = pred_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 20
