"""Stage 2 runner: anti-leakage retrieval + cached evidence + two-stage ensemble + offline evaluation."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from src.cdf import resolve_target_cdf_length, validate_cdf
from src.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_EVIDENCE_CACHE_DIR,
    DEFAULT_STAGE2_OUTPUT_DIR,
    AppConfig,
    load_config,
)
from src.evaluator import EvalReport, evaluate_predictions, print_eval_summary
from src.forecaster import TwoStageForecaster
from src.llm_client import LLMClientProtocol, MockLLMClient, OpenAICompatibleLLMClient
from src.retrieval import RetrievalPipeline
from src.run_stage1 import _print_summary, load_sanitized_questions
from src.schemas import (
    BinaryPrediction,
    DiscretePrediction,
    EvidenceBundle,
    MC_SUM_TOLERANCE,
    MultipleChoicePrediction,
    NumericPrediction,
    PredictionRecord,
    SanitizedQuestion,
    Stage1Summary,
)

logger = logging.getLogger(__name__)


async def run_stage2_async(
    config: AppConfig,
    *,
    mock_mode: bool = False,
    refresh_cache: bool = False,
    run_eval: bool = True,
    llm_client: Optional[LLMClientProtocol] = None,
) -> tuple[list[PredictionRecord], Stage1Summary, Optional[EvalReport]]:
    """Run full Stage 2 pipeline: sanitize -> retrieve/cache -> two-stage forecast -> evaluate."""
    questions = load_sanitized_questions(config.dataset_path)
    total_questions = len(questions)

    owned_client: Optional[OpenAICompatibleLLMClient] = None
    if llm_client is None:
        if mock_mode:
            llm_client = MockLLMClient(model=f"mock-{config.deepseek_model}")
        else:
            owned_client = OpenAICompatibleLLMClient(config)
            llm_client = owned_client

    retrieval = RetrievalPipeline(
        llm_client=llm_client,
        config=config,
        offline_mode=mock_mode,
    )
    models = [llm_client.model] if mock_mode else list(config.ensemble_models)
    forecaster = TwoStageForecaster(
        llm_client=llm_client,
        config=config,
        models=models,
        samples_per_model=config.ensemble_samples,
    )

    sem = asyncio.Semaphore(config.max_concurrency)
    started_all = time.perf_counter()

    # Step 1: Build or load locked evidence bundles into cache/evidence_bundles/<post_id>.json
    async def _retrieve_one(
        idx: int, q: SanitizedQuestion
    ) -> tuple[int, EvidenceBundle, Path, bool]:
        async with sem:
            bundle, path, from_cache = await retrieval.build_or_load_bundle(
                q, refresh_cache=refresh_cache
            )
            ext_count = sum(1 for it in bundle.items if it.category != "question_embedded_context")
            logger.info(
                "[Retrieve %02d/%02d] pid=%d domain=%-18s cached=%-5s items=%d (ext=%d) urls=%d",
                idx + 1,
                total_questions,
                q.post_id,
                bundle.domain,
                str(from_cache),
                len(bundle.items),
                ext_count,
                len(bundle.official_resolution_urls),
            )
            return idx, bundle, path, from_cache

    # Step 2: Run two-stage reasoning + ensemble per question
    async def _forecast_one(
        idx: int, q: SanitizedQuestion, bundle: EvidenceBundle, bundle_path: Path
    ) -> tuple[int, Optional[PredictionRecord], Optional[str]]:
        async with sem:
            try:
                rec = await forecaster.aforecast_with_evidence(
                    q,
                    bundle,
                    evidence_bundle_path=str(bundle_path),
                )
                logger.info(
                    "[Forecast %02d/%02d] OK | type=%-15s qid=%d parse=%-14s members=%d latency=%.2fs tokens=%d",
                    idx + 1,
                    total_questions,
                    q.type,
                    q.question_id,
                    rec.parse_method,
                    len(rec.ensemble_members),
                    rec.latency_seconds,
                    rec.usage.total_tokens,
                )
                return idx, rec, None
            except Exception as exc:
                logger.exception("[Forecast %02d/%02d] FAILED qid=%d", idx + 1, total_questions, q.question_id)
                return idx, None, f"qid={q.question_id}: {type(exc).__name__}: {exc}"

    try:
        ret_results = await asyncio.gather(
            *[asyncio.create_task(_retrieve_one(i, q)) for i, q in enumerate(questions)]
        )
        ret_results.sort(key=lambda item: item[0])

        fc_tasks = [
            asyncio.create_task(_forecast_one(i, questions[i], bundle, bpath))
            for i, bundle, bpath, _ in ret_results
        ]
        raw_results = await asyncio.gather(*fc_tasks)
    finally:
        if owned_client is not None:
            await owned_client.aclose()

    total_elapsed = time.perf_counter() - started_all
    raw_results.sort(key=lambda item: item[0])

    records: list[PredictionRecord] = []
    errors: list[str] = []
    by_type = Counter()
    cdf_checked = 0
    cdf_passed = 0
    mc_checked = 0
    mc_max_err = 0.0
    question_by_id = {q.question_id: q for q in questions}

    for _, rec, err in raw_results:
        if err is not None or rec is None:
            errors.append(err or "Unknown failure")
            continue

        records.append(rec)
        by_type[rec.question_type] += 1
        q = question_by_id[rec.question_id]
        payload = rec.prediction

        if not payload.reasoning.strip():
            errors.append(f"qid={rec.question_id}: empty reasoning")

        if isinstance(payload, BinaryPrediction):
            if not (config.prob_min - 1e-9 <= payload.probability <= config.prob_max + 1e-9):
                errors.append(
                    f"qid={rec.question_id}: binary probability {payload.probability} outside "
                    f"[{config.prob_min}, {config.prob_max}]"
                )
        elif isinstance(payload, MultipleChoicePrediction):
            mc_checked += 1
            err_sum = abs(sum(payload.probabilities.values()) - 1.0)
            if err_sum > mc_max_err:
                mc_max_err = err_sum
            if err_sum >= MC_SUM_TOLERANCE:
                errors.append(f"qid={rec.question_id}: MC sum error {err_sum:.6f} >= {MC_SUM_TOLERANCE}")
        elif isinstance(payload, (NumericPrediction, DiscretePrediction)):
            cdf_checked += 1
            ok, cdf_errs = validate_cdf(
                payload.cdf,
                open_lower_bound=q.open_lower_bound,
                open_upper_bound=q.open_upper_bound,
                expected_len=resolve_target_cdf_length(q),
            )
            if ok:
                cdf_passed += 1
            else:
                errors.append(f"qid={rec.question_id}: invalid CDF: {'; '.join(cdf_errs)}")

    # Include retrieval compression tokens in total token telemetry.
    ret_prompt = sum(b.compression_usage.prompt_tokens for _, b, _, cached in ret_results if not cached)
    ret_completion = sum(
        b.compression_usage.completion_tokens for _, b, _, cached in ret_results if not cached
    )
    total_prompt = ret_prompt + sum(r.usage.prompt_tokens for r in records)
    total_completion = ret_completion + sum(r.usage.completion_tokens for r in records)
    total_tokens = total_prompt + total_completion
    total_retries = sum(r.retries for r in records)
    total_warnings = sum(len(r.warnings) for r in records)
    llm_failed = sum(1 for r in records if not r.llm_succeeded)
    if llm_failed > 0:
        errors.append(f"{llm_failed}/{total_questions} questions failed all LLM member calls.")
    failed = total_questions - len(records)

    all_passed = (
        failed == 0
        and llm_failed == 0
        and len(records) == total_questions
        and cdf_passed == cdf_checked
        and mc_max_err < MC_SUM_TOLERANCE
        and len(errors) == 0
    )

    summary = Stage1Summary(
        dataset_path=str(config.dataset_path),
        model="+".join(models),
        mock_mode=mock_mode,
        total_questions=total_questions,
        succeeded=len(records),
        failed=failed,
        llm_failed=llm_failed,
        by_type_counts=dict(sorted(by_type.items())),
        cdf_checked=cdf_checked,
        cdf_passed=cdf_passed,
        multiple_choice_checked=mc_checked,
        multiple_choice_max_sum_error=round(mc_max_err, 10),
        total_elapsed_seconds=round(total_elapsed, 4),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_tokens,
        total_retries=total_retries,
        total_warnings=total_warnings,
        all_acceptance_criteria_passed=all_passed,
        errors=errors,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = config.output_dir / "predictions.jsonl"
    summary_path = config.output_dir / "summary.json"

    with predictions_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")

    eval_report: Optional[EvalReport] = None
    if run_eval and records:
        eval_report = evaluate_predictions(
            predictions_path=predictions_path,
            dataset_path=config.dataset_path,
            output_dir=config.output_dir,
            evidence_dir=config.evidence_cache_dir,
        )

    return records, summary, eval_report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 2: time-safe retrieval + two-stage ensemble forecasting + offline evaluation."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_STAGE2_OUTPUT_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_CACHE_DIR)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--samples", type=int, default=None, help="Ensemble samples per model (default 2).")
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Rebuild cached evidence bundles even if cache/evidence_bundles/<post_id>.json exists.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip automatic offline evaluation after forecasting.",
    )
    parser.add_argument("--mock", action="store_true", help="Run offline with MockLLMClient.")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    try:
        config = load_config(
            require_api_key=not args.mock,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            evidence_cache_dir=args.evidence_dir,
            max_concurrency=args.concurrency,
            ensemble_samples=args.samples,
            strict_no_leakage=True,
        )
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    _, summary, eval_report = asyncio.run(
        run_stage2_async(
            config,
            mock_mode=args.mock,
            refresh_cache=args.refresh_cache,
            run_eval=not args.no_eval,
        )
    )
    _print_summary(summary, config.output_dir)
    if eval_report is not None:
        print_eval_summary(eval_report, output_dir=config.output_dir)
    return 0 if summary.all_acceptance_criteria_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
