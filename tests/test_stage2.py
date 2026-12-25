"""Unit and offline end-to-end tests for Stage 2 retrieval, two-stage forecasting, and evaluator."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.config import AppConfig
from src.evaluator import evaluate_predictions
from src.llm_client import MockLLMClient
from src.retrieval import (
    RetrievalPipeline,
    classify_domain_regex,
    enforce_time_cutoff,
    extract_urls_from_question,
    parse_utc_datetime,
)
from src.run_stage1 import load_sanitized_questions
from src.run_stage2 import run_stage2_async
from src.sanitizer import FORBIDDEN_FIELDS, assert_no_forbidden_fields
from src.schemas import EvidenceItem

DATASET_PATH = Path(__file__).resolve().parent.parent / "futureeval_summer2026_20q.json"


def test_time_cutoff_filter_blocks_future_and_unverified_items():
    cutoff = parse_utc_datetime("2026-08-18T12:00:00Z")
    assert cutoff == datetime(2026, 8, 18, 12, 0, tzinfo=timezone.utc)

    items = [
        EvidenceItem(
            source_name="fred",
            category="historical_finance_macro",
            title="Pre-cutoff valid data",
            published_at="2026-08-15T00:00:00Z",
            cutoff_verified=True,
            time_cutoff_status="verified_time_cutoff",
            snippet="Safe historical metric",
        ),
        EvidenceItem(
            source_name="news_future",
            category="general_news_search",
            title="Post-cutoff spoiler article",
            published_at="2026-09-01T10:00:00Z",
            cutoff_verified=True,
            time_cutoff_status="verified_time_cutoff",
            snippet="Spoiler after resolution",
        ),
        EvidenceItem(
            source_name="live_scraper",
            category="official_resolution_page",
            title="Live page without cutoff",
            published_at="2026-08-10T00:00:00Z",
            cutoff_verified=False,
            time_cutoff_status="unverified_time_cutoff",
            snippet="Unverified live page",
        ),
        EvidenceItem(
            source_name="undated",
            category="general_news_search",
            title="Undated snippet",
            published_at=None,
            cutoff_verified=True,
            time_cutoff_status="verified_time_cutoff",
            snippet="No date",
        ),
    ]

    kept, warnings = enforce_time_cutoff(items, cutoff_utc=cutoff, strict_no_leakage=True)
    assert len(kept) == 1
    assert kept[0].title == "Pre-cutoff valid data"
    assert len(warnings) == 3


def test_retrieval_url_extraction_domain_and_caching(tmp_path: Path):
    qs = load_sanitized_questions(DATASET_PATH)
    q_ebola = next(q for q in qs if q.post_id == 45175)
    off_urls, bg_urls = extract_urls_from_question(q_ebola)
    assert any("who.int" in u for u in off_urls)
    assert classify_domain_regex(q_ebola) == "public_health"

    cfg = AppConfig(
        deepseek_api_key="",
        evidence_cache_dir=tmp_path / "evidence_bundles",
        strict_no_leakage=True,
    )
    pipeline = RetrievalPipeline(MockLLMClient(), cfg, offline_mode=True)
    bundle1, path1, cached1 = asyncio.run(pipeline.build_or_load_bundle(q_ebola))
    assert cached1 is False
    assert path1.exists()
    assert_no_forbidden_fields(bundle1.model_dump())

    # Unverified sources must be explicitly marked and disabled.
    statuses = {s.source_name: s for s in bundle1.source_statuses}
    assert statuses["official_resolution_page"].time_cutoff_status == "unverified_time_cutoff"
    assert statuses["official_resolution_page"].status == "skipped_unverified_time_cutoff"
    assert statuses["prediction_market_anchor"].time_cutoff_status == "unverified_time_cutoff"

    # Second call should load directly from cache.
    bundle2, path2, cached2 = asyncio.run(pipeline.build_or_load_bundle(q_ebola))
    assert cached2 is True
    assert path2 == path1
    assert bundle2.post_id == q_ebola.post_id


def test_stage2_end_to_end_mock_and_evaluator(tmp_path: Path):
    cfg = AppConfig(
        deepseek_api_key="",
        dataset_path=DATASET_PATH,
        output_dir=tmp_path / "stage2_eval",
        evidence_cache_dir=tmp_path / "evidence_bundles",
        ensemble_samples=2,
        max_concurrency=4,
        strict_no_leakage=True,
    )
    records, summary, report = asyncio.run(run_stage2_async(cfg, mock_mode=True))

    assert summary.succeeded == 20
    assert summary.failed == 0
    assert summary.all_acceptance_criteria_passed is True
    assert len(records) == 20
    assert all(r.stage1_base_rate is not None for r in records)
    assert all(len(r.ensemble_members) == 2 for r in records)

    # Verify all 20 evidence bundles cached and leak-free.
    cached_files = list(cfg.evidence_cache_dir.glob("*.json"))
    assert len(cached_files) == 20
    for f in cached_files:
        raw_txt = f.read_text(encoding="utf-8")
        obj = json.loads(raw_txt)
        for forbidden in FORBIDDEN_FIELDS:
            assert forbidden not in obj

    # Verify evaluator output including discrete above_upper_bound (#45206).
    assert report is not None
    assert report.total_evaluated == 20
    assert set(report.by_type.keys()) == {"binary", "discrete", "multiple_choice", "numeric"}
    assert len(report.worst_5) == 5
    for w in report.worst_5:
        assert w.diagnosis_category in {"检索缺失", "分布过窄", "概率过自信"}

    q_45206 = next(x for x in report.per_question if x.post_id == 45206)
    assert q_45206.resolution == "above_upper_bound"
    assert q_45206.log_score < 0.0

    assert (cfg.output_dir / "score_report.json").exists()
    assert (cfg.output_dir / "score_report.md").exists()

    # Re-evaluate standalone via evaluate_predictions with custom predictions path.
    report2 = evaluate_predictions(
        predictions_path=cfg.output_dir / "predictions.jsonl",
        dataset_path=DATASET_PATH,
        output_dir=tmp_path / "re_eval",
        evidence_dir=cfg.evidence_cache_dir,
    )
    assert report2.overall_mean_log_score == pytest.approx(report.overall_mean_log_score)
