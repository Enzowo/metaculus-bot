"""Stage 1 runner: executes the 20-question FutureEval benchmark locally."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from src.cdf import resolve_target_cdf_length, validate_cdf
from src.config import DEFAULT_DATASET_PATH, DEFAULT_OUTPUT_DIR, AppConfig, load_config
from src.forecaster import MinimalForecaster
from src.llm_client import LLMClientProtocol, MockLLMClient, OpenAICompatibleLLMClient
from src.sanitizer import sanitize_dataset
from src.schemas import (
    BinaryPrediction,
    DiscretePrediction,
    MC_SUM_TOLERANCE,
    MultipleChoicePrediction,
    NumericPrediction,
    PredictionRecord,
    SanitizedQuestion,
    Stage1Summary,
)

logger = logging.getLogger(__name__)


def load_sanitized_questions(dataset_path: Path) -> list[SanitizedQuestion]:
    """Load dataset JSON and immediately strip forbidden fields via sanitizer."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    raw_questions = raw.get("questions") if isinstance(raw, dict) else raw
    if not isinstance(raw_questions, list):
        raise ValueError(f"Invalid dataset format in {dataset_path}: expected list of questions")
    return sanitize_dataset(raw_questions)


async def run_stage1_async(
    config: AppConfig,
    *,
    mock_mode: bool = False,
    llm_client: Optional[LLMClientProtocol] = None,
) -> tuple[list[PredictionRecord], Stage1Summary]:
    """Run all questions concurrently, validate acceptance criteria, and persist outputs."""
    questions = load_sanitized_questions(config.dataset_path)
    total_questions = len(questions)

    owned_client: Optional[OpenAICompatibleLLMClient] = None
    if llm_client is None:
        if mock_mode:
            llm_client = MockLLMClient(model=f"mock-{config.deepseek_model}")
        else:
            owned_client = OpenAICompatibleLLMClient(config)
            llm_client = owned_client

    forecaster = MinimalForecaster(llm_client=llm_client, config=config)
    sem = asyncio.Semaphore(config.max_concurrency)

    started_all = time.perf_counter()

    async def _run_one(idx: int, q: SanitizedQuestion) -> tuple[int, Optional[PredictionRecord], Optional[str]]:
        async with sem:
            try:
                rec = await forecaster.aforecast(q)
                logger.info(
                    "[%02d/%02d] OK | type=%-15s qid=%d parse=%s latency=%.2fs tokens=%d retries=%d",
                    idx + 1,
                    total_questions,
                    q.type,
                    q.question_id,
                    rec.parse_method,
                    rec.latency_seconds,
                    rec.usage.total_tokens,
                    rec.retries,
                )
                return idx, rec, None
            except Exception as exc:
                logger.exception("[%02d/%02d] FAILED qid=%d", idx + 1, total_questions, q.question_id)
                return idx, None, f"qid={q.question_id}: {type(exc).__name__}: {exc}"

    try:
        tasks = [asyncio.create_task(_run_one(i, q)) for i, q in enumerate(questions)]
        raw_results = await asyncio.gather(*tasks)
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
            s = sum(payload.probabilities.values())
            err_sum = abs(s - 1.0)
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

    total_prompt = sum(r.usage.prompt_tokens for r in records)
    total_completion = sum(r.usage.completion_tokens for r in records)
    total_tokens = sum(r.usage.total_tokens for r in records)
    total_retries = sum(r.retries for r in records)
    total_warnings = sum(len(r.warnings) for r in records)
    llm_failed = sum(1 for r in records if not r.llm_succeeded)
    if llm_failed > 0:
        errors.append(f"{llm_failed}/{total_questions} questions failed LLM API calls and fell back to prior.")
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
        model=llm_client.model,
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

    # Persist outputs to local output directory only (never submit to Metaculus).
    config.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = config.output_dir / "predictions.jsonl"
    summary_path = config.output_dir / "summary.json"

    with predictions_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")

    summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return records, summary


def _print_summary(summary: Stage1Summary, output_dir: Path) -> None:
    print("\n================ Stage 1 Smoke Run Summary ================")
    print(f"Model                 : {summary.model} (mock={summary.mock_mode})")
    print(f"Dataset               : {summary.dataset_path}")
    print(f"Outputs               : {output_dir / 'predictions.jsonl'} & {output_dir / 'summary.json'}")
    print(f"Succeeded / Total     : {summary.succeeded}/{summary.total_questions} (failed={summary.failed}, llm_failed={summary.llm_failed})")
    print(f"By Type               : {summary.by_type_counts}")
    print(f"CDF Validation        : {summary.cdf_passed}/{summary.cdf_checked} passed (dynamic target_len, mono, step<=0.20)")
    print(f"MC Max Sum Error      : {summary.multiple_choice_max_sum_error:.2e} (checked={summary.multiple_choice_checked}, tol<1e-4)")
    print(f"Total Elapsed         : {summary.total_elapsed_seconds:.2f}s")
    print(
        f"Total Tokens          : {summary.total_tokens} "
        f"(prompt={summary.total_prompt_tokens}, completion={summary.total_completion_tokens})"
    )
    print(f"Retries / Warnings    : retries={summary.total_retries}, warnings={summary.total_warnings}")
    print(f"Acceptance Criteria   : {'PASS' if summary.all_acceptance_criteria_passed else 'FAIL'}")
    if summary.errors:
        print("Errors:")
        for e in summary.errors:
            print(f"  - {e}")
    print("===========================================================\n")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 smoke test on the 20-question Metaculus FutureEval benchmark."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the benchmark JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write predictions.jsonl and summary.json.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override LLM_MAX_CONCURRENCY.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with offline MockLLMClient to verify architecture without calling external API.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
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
            max_concurrency=args.concurrency,
        )
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    _, summary = asyncio.run(run_stage1_async(config, mock_mode=args.mock))
    _print_summary(summary, config.output_dir)
    return 0 if summary.all_acceptance_criteria_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
