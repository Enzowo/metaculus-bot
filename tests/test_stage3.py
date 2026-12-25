"""Unit and offline end-to-end tests for Stage 3 A/B validation, shrinkage, Python agent, and dry-run adapter."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from src.cdf import _standardize_cdf
from src.compare_ab import compare_experiments
from src.config import AppConfig
from src.forecaster import MinimalForecaster, TwoStageForecaster, run_safe_python_calc
from src.llm_client import MockLLMClient
from src.metaculus_adapter import MetaculusAdapter
from src.retrieval import RetrievalPipeline
from src.run_ab import load_locked_evidence_bundles, run_ab_suite_async
from src.run_stage1 import load_sanitized_questions
from src.schemas import BinaryPrediction, MultipleChoicePrediction, NumericPrediction

DATASET_PATH = Path(__file__).resolve().parent.parent / "futureeval_summer2026_20q.json"
AB_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "ab_experiments.json"


def test_cross_50_disagreement_shrinkage_binary_and_mc():
    cfg = AppConfig(deepseek_api_key="", prob_min=0.03, prob_max=0.97)
    fc = TwoStageForecaster(
        MockLLMClient(),
        cfg,
        models=["m1", "m2"],
        samples_per_model=1,
        disagreement_shrinkage_k=0.8,
    )
    qs = load_sanitized_questions(DATASET_PATH)
    q_bin = next(q for q in qs if q.type == "binary")
    q_mc = next(q for q in qs if q.type == "multiple_choice")

    # Binary cross-50% disagreement: 0.70 vs 0.40 -> mean 0.55 -> shrunk = 0.5 + 0.8*(0.05) = 0.54
    warns: list[str] = []
    agg_bin, shrunk_bin = fc._aggregate_payloads(
        q_bin,
        [
            BinaryPrediction(probability=0.70, reasoning="m1"),
            BinaryPrediction(probability=0.40, reasoning="m2"),
        ],
        warns,
    )
    assert shrunk_bin is True
    assert isinstance(agg_bin, BinaryPrediction)
    assert agg_bin.probability == pytest.approx(0.54, abs=1e-5)

    # Binary agreement (both < 0.5): 0.20 vs 0.40 -> mean 0.30, NOT shrunk
    warns2: list[str] = []
    agg_bin2, shrunk_bin2 = fc._aggregate_payloads(
        q_bin,
        [
            BinaryPrediction(probability=0.20, reasoning="m1"),
            BinaryPrediction(probability=0.40, reasoning="m2"),
        ],
        warns2,
    )
    assert shrunk_bin2 is False
    assert isinstance(agg_bin2, BinaryPrediction)
    assert agg_bin2.probability == pytest.approx(0.30, abs=1e-5)

    # Multiple choice cross-50% disagreement on first option
    opts = q_mc.options or []
    p1 = {opts[0]: 0.70}
    p2 = {opts[0]: 0.40}
    rem1 = 0.30 / (len(opts) - 1)
    rem2 = 0.60 / (len(opts) - 1)
    for o in opts[1:]:
        p1[o] = rem1
        p2[o] = rem2
    warns_mc: list[str] = []
    agg_mc, shrunk_mc = fc._aggregate_payloads(
        q_mc,
        [
            MultipleChoicePrediction(probabilities=p1, reasoning="m1"),
            MultipleChoicePrediction(probabilities=p2, reasoning="m2"),
        ],
        warns_mc,
    )
    assert shrunk_mc is True
    assert isinstance(agg_mc, MultipleChoicePrediction)
    assert abs(sum(agg_mc.probabilities.values()) - 1.0) < 1e-4

    # Numeric pointwise 201-pt CDF mean
    q_num = next(q for q in qs if q.type == "numeric")
    cdf1 = _standardize_cdf([i / 200.0 for i in range(201)], open_lower_bound=True, open_upper_bound=True)
    cdf2 = _standardize_cdf([(i / 200.0) ** 2 for i in range(201)], open_lower_bound=True, open_upper_bound=True)
    warns_num: list[str] = []
    agg_num, _ = fc._aggregate_payloads(
        q_num,
        [
            NumericPrediction(quantiles={"0.5": 10.0}, cdf=cdf1, reasoning="m1"),
            NumericPrediction(quantiles={"0.5": 14.0}, cdf=cdf2, reasoning="m2"),
        ],
        warns_num,
    )
    assert isinstance(agg_num, NumericPrediction)
    assert len(agg_num.cdf) == 201
    assert agg_num.quantiles["0.5"] == pytest.approx(12.0)


def test_safe_python_sandbox_allows_math_and_blocks_imports():
    ok, out = run_safe_python_calc("x = math.sqrt(16) + statistics.mean([2, 4])\nprint(f'val={x:.1f}')")
    assert ok is True
    assert "val=7.0" in out

    ok_bad, msg_bad = run_safe_python_calc("import os\nprint(os.listdir('.'))")
    assert ok_bad is False
    assert "Blocked" in msg_bad


def test_metaculus_adapter_full_dry_run_simulation():
    raw_all = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["questions"]
    # Pick 1 of each type (binary, numeric, discrete with ioc!=200, multiple_choice)
    picked = [
        next(q for q in raw_all if q["type"] == "binary"),
        next(q for q in raw_all if q["type"] == "numeric"),
        next(q for q in raw_all if q["post_id"] == 45066),  # discrete ioc=96
        next(q for q in raw_all if q["type"] == "multiple_choice"),
    ]
    adapter = MetaculusAdapter(dry_run=True)
    fc = MinimalForecaster(MockLLMClient(), AppConfig(deepseek_api_key=""))
    sim = adapter.simulate_dry_run_pipeline(
        picked,
        fc.forecast,
        tournament_slug="bot-testing-area",
        project_id=32977,
    )
    assert sim["dry_run"] is True
    assert sim["project_id"] == 32977
    assert sim["total_simulated"] == 4
    assert sim["all_payloads_valid"] is True
    assert all(item["is_private_comment"] is True for item in sim["items"])
    discrete_item = next(item for item in sim["items"] if item["post_id"] == 45066)
    assert discrete_item["cdf_length"] == 97


def test_stage3_ab_suite_offline_mock(tmp_path: Path):
    qs = load_sanitized_questions(DATASET_PATH)
    evidence_dir = tmp_path / "evidence_bundles"
    cfg = AppConfig(
        deepseek_api_key="",
        dataset_path=DATASET_PATH,
        evidence_cache_dir=evidence_dir,
        output_dir=tmp_path / "stage3_ab",
        max_concurrency=4,
    )

    # First lock 20 evidence bundles
    ret = RetrievalPipeline(MockLLMClient(), cfg, offline_mode=True)
    for q in qs:
        asyncio.run(ret.build_or_load_bundle(q))

    bundles, lock_sha = load_locked_evidence_bundles(qs, evidence_dir)
    assert len(bundles) == 20
    assert len(lock_sha) == 16

    stage3_dir = tmp_path / "stage3_ab"
    prod_cfg = tmp_path / "config" / "prod.json"
    summaries, winner = asyncio.run(
        run_ab_suite_async(
            cfg,
            ab_config_path=AB_CONFIG_PATH,
            stage3_dir=stage3_dir,
            prod_config_path=prod_cfg,
            mock_mode=True,
        )
    )
    assert len(summaries) == 4
    assert all(s.evidence_lock_sha256 == lock_sha for s in summaries)
    assert all(s.all_acceptance_criteria_passed for s in summaries)
    assert (stage3_dir / "ab_comparison.md").exists()
    assert (stage3_dir / "ab_comparison.json").exists()
    assert prod_cfg.exists()
    assert winner in {s.experiment_name for s in summaries}

    # Verify standalone compare_experiments re-runs cleanly
    rows, winner_row = compare_experiments(
        stage3_dir=stage3_dir,
        dataset_path=DATASET_PATH,
        ab_config_path=AB_CONFIG_PATH,
        prod_config_path=prod_cfg,
    )
    assert len(rows) == 4
    assert winner_row.exp_name == winner
