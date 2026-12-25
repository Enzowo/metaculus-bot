"""Stage 3 controlled A/B experiment runner on locked Stage 2 evidence bundles."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from src.cdf import resolve_target_cdf_length, validate_cdf
from src.compare_ab import compare_experiments
from src.config import (
    DEFAULT_AB_CONFIG_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_EVIDENCE_CACHE_DIR,
    DEFAULT_PROD_CONFIG_PATH,
    DEFAULT_STAGE3_OUTPUT_DIR,
    AppConfig,
    load_config,
)
from src.evaluator import evaluate_predictions
from src.forecaster import TwoStageForecaster
from src.llm_client import LLMClientProtocol, MockLLMClient, OpenAICompatibleLLMClient
from src.run_stage1 import load_sanitized_questions
from src.sanitizer import assert_no_forbidden_fields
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


def load_locked_evidence_bundles(
    questions: list[SanitizedQuestion],
    evidence_dir: Path,
) -> tuple[dict[int, tuple[EvidenceBundle, Path]], str]:
    """Load all 20 locked Stage 2 evidence bundles and compute a SHA-256 integrity hash.

    Refuses to modify or regenerate bundles so every A/B experiment sees the exact
    same pre-cutoff evidence.
    """
    bundles: dict[int, tuple[EvidenceBundle, Path]] = {}
    hasher = hashlib.sha256()

    missing: list[int] = []
    for q in sorted(questions, key=lambda x: x.post_id):
        p = evidence_dir / f"{q.post_id}.json"
        if not p.exists():
            missing.append(q.post_id)
            continue
        raw_bytes = p.read_bytes()
        hasher.update(f"{q.post_id}:".encode("utf-8"))
        hasher.update(raw_bytes)
        bundle = EvidenceBundle.model_validate_json(raw_bytes.decode("utf-8"))
        assert_no_forbidden_fields(bundle.model_dump())
        bundles[q.post_id] = (bundle, p)

    if missing:
        raise FileNotFoundError(
            f"Missing locked Stage 2 evidence bundles in {evidence_dir} for post_ids={missing}. "
            "Run Stage 2 first so all 20 bundles are locked before A/B experiments."
        )

    return bundles, hasher.hexdigest()[:16]


def resolve_experiment_models(
    exp_spec: dict[str, Any],
    config: AppConfig,
    *,
    mock_mode: bool = False,
) -> list[str]:
    """Resolve model list from experiment spec + .env overrides."""
    if exp_spec.get("models"):
        models = [str(m).strip() for m in exp_spec["models"] if str(m).strip()]
    else:
        src = exp_spec.get("models_source", "cheap")
        if src == "cheap":
            models = [config.deepseek_model]
        elif src == "strong":
            models = [config.strong_model_1]
        elif src == "ensemble":
            # Use ENSEMBLE_MODELS from .env when >= 2 models are configured;
            # otherwise combine [DEEPSEEK_MODEL, STRONG_MODEL_1] for a 2-model ensemble.
            if len(config.ensemble_models) >= 2:
                models = list(config.ensemble_models)
            else:
                models = list(dict.fromkeys([config.deepseek_model, config.strong_model_1]))
        else:
            raise ValueError(f"Unknown models_source: {src!r}")

    if mock_mode:
        return [f"mock-{m}" for m in models]
    return models


async def run_single_experiment_async(
    exp_spec: dict[str, Any],
    questions: list[SanitizedQuestion],
    locked_bundles: dict[int, tuple[EvidenceBundle, Path]],
    evidence_lock_sha256: str,
    config: AppConfig,
    *,
    stage3_dir: Path,
    mock_mode: bool = False,
    llm_client: Optional[LLMClientProtocol] = None,
) -> tuple[Stage1Summary, Path]:
    """Execute one controlled A/B experiment and persist outputs + evaluation report."""
    exp_name = str(exp_spec["name"])
    exp_dir = stage3_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    resolved_models = resolve_experiment_models(exp_spec, config, mock_mode=mock_mode)
    samples_per_model = int(exp_spec.get("samples_per_model", 1))
    max_tokens = int(exp_spec.get("max_tokens", config.max_tokens))
    timeout_seconds = float(exp_spec.get("timeout_seconds", config.timeout_seconds))
    temperature = float(exp_spec.get("temperature", config.temperature))
    max_format_retries = int(exp_spec.get("max_format_retries", 1))
    shrinkage_k = exp_spec.get("disagreement_shrinkage_k")
    enable_python_agent = bool(exp_spec.get("enable_python_agent", False))

    exp_config = config.model_copy(
        update={
            "max_tokens": max_tokens,
            "timeout_seconds": timeout_seconds,
            "temperature": temperature,
            "output_dir": exp_dir,
        }
    )

    owned_client: Optional[OpenAICompatibleLLMClient] = None
    if llm_client is None:
        if mock_mode:
            llm_client = MockLLMClient(model=resolved_models[0])
        else:
            owned_client = OpenAICompatibleLLMClient(exp_config)
            llm_client = owned_client

    forecaster = TwoStageForecaster(
        llm_client=llm_client,
        config=exp_config,
        models=resolved_models,
        samples_per_model=samples_per_model,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        disagreement_shrinkage_k=float(shrinkage_k) if shrinkage_k is not None else None,
        max_format_retries=max_format_retries,
        enable_python_agent=enable_python_agent,
        enable_binary_py_agent=bool(exp_spec.get("enable_binary_py_agent", False)),
        experiment_name=exp_name,
    )

    sem = asyncio.Semaphore(config.max_concurrency)
    total_questions = len(questions)
    started_all = time.perf_counter()

    async def _run_one(
        idx: int, q: SanitizedQuestion
    ) -> tuple[int, Optional[PredictionRecord], Optional[str]]:
        bundle, bpath = locked_bundles[q.post_id]
        async with sem:
            try:
                rec = await forecaster.aforecast_with_evidence(
                    q,
                    bundle,
                    evidence_bundle_path=str(bpath),
                )
                logger.info(
                    "[%s %02d/%02d] OK | type=%-15s qid=%d parse=%-14s trunc=%-5s fmt_ret=%d lat=%.1fs tok=%d",
                    exp_name,
                    idx + 1,
                    total_questions,
                    q.type,
                    q.question_id,
                    rec.parse_method,
                    str(rec.truncated),
                    rec.format_retries,
                    rec.latency_seconds,
                    rec.usage.total_tokens,
                )
                return idx, rec, None
            except Exception as exc:
                logger.exception("[%s %02d/%02d] FAILED qid=%d", exp_name, idx + 1, total_questions, q.question_id)
                return idx, None, f"qid={q.question_id}: {type(exc).__name__}: {exc}"

    try:
        raw_results = await asyncio.gather(
            *[asyncio.create_task(_run_one(i, q)) for i, q in enumerate(questions)]
        )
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
    q_by_id = {q.question_id: q for q in questions}

    for _, rec, err in raw_results:
        if err is not None or rec is None:
            errors.append(err or "Unknown failure")
            continue
        records.append(rec)
        by_type[rec.question_type] += 1
        q = q_by_id[rec.question_id]
        payload = rec.prediction
        if isinstance(payload, BinaryPrediction):
            if not (config.prob_min - 1e-9 <= payload.probability <= config.prob_max + 1e-9):
                errors.append(f"qid={rec.question_id}: binary prob out of clamp bounds")
        elif isinstance(payload, MultipleChoicePrediction):
            mc_checked += 1
            err_sum = abs(sum(payload.probabilities.values()) - 1.0)
            mc_max_err = max(mc_max_err, err_sum)
            if err_sum >= MC_SUM_TOLERANCE:
                errors.append(f"qid={rec.question_id}: MC sum err {err_sum}")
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
    total_tokens = total_prompt + total_completion
    total_retries = sum(r.retries for r in records)
    total_warnings = sum(len(r.warnings) for r in records)
    llm_failed = sum(1 for r in records if not r.llm_succeeded)
    truncation_count = sum(1 for r in records if r.truncated)
    format_retry_count = sum(r.format_retries for r in records)
    failed = total_questions - len(records)

    if llm_failed > 0:
        errors.append(f"{llm_failed}/{total_questions} questions failed LLM calls.")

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
        model="+".join(resolved_models),
        mock_mode=mock_mode,
        experiment_name=exp_name,
        evidence_lock_sha256=evidence_lock_sha256,
        total_questions=total_questions,
        succeeded=len(records),
        failed=failed,
        llm_failed=llm_failed,
        truncation_count=truncation_count,
        format_retry_count=format_retry_count,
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

    frozen_spec = dict(exp_spec)
    frozen_spec["resolved_models"] = resolved_models
    frozen_spec["evidence_lock_sha256"] = evidence_lock_sha256
    (exp_dir / "exp_config.json").write_text(
        json.dumps(frozen_spec, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    preds_path = exp_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    (exp_dir / "summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    # Automatically run offline evaluator for this experiment.
    eval_report = evaluate_predictions(
        predictions_path=preds_path,
        dataset_path=config.dataset_path,
        output_dir=exp_dir,
        evidence_dir=config.evidence_cache_dir,
    )
    logger.info(
        "=== Completed %s | BaseLog=%+.4f | Log=%+.4f | Brier/RPS=%.4f | trunc=%d | fail=%d | elapsed=%.1fs ===",
        exp_name,
        eval_report.overall_mean_baseline_log_score,
        eval_report.overall_mean_log_score,
        eval_report.overall_mean_brier_or_rps,
        truncation_count,
        failed + llm_failed,
        total_elapsed,
    )
    return summary, exp_dir


async def run_ab_suite_async(
    config: AppConfig,
    *,
    ab_config_path: Path = DEFAULT_AB_CONFIG_PATH,
    stage3_dir: Path = DEFAULT_STAGE3_OUTPUT_DIR,
    prod_config_path: Path = DEFAULT_PROD_CONFIG_PATH,
    selected_experiments: Optional[list[str]] = None,
    mock_mode: bool = False,
) -> tuple[list[Stage1Summary], str]:
    """Run all selected A/B experiments strictly on locked Stage 2 evidence bundles."""
    raw_cfg = json.loads(ab_config_path.read_text(encoding="utf-8"))
    exp_specs: list[dict[str, Any]] = list(raw_cfg.get("experiments") or [])
    if selected_experiments:
        wanted = set(selected_experiments)
        exp_specs = [e for e in exp_specs if e["name"] in wanted]
    if not exp_specs:
        raise ValueError(f"No matching experiments in {ab_config_path} (filter={selected_experiments})")

    questions = load_sanitized_questions(config.dataset_path)
    locked_bundles, lock_sha = load_locked_evidence_bundles(questions, config.evidence_cache_dir)
    logger.info(
        "Locked %d evidence bundles from %s (sha256=%s)",
        len(locked_bundles),
        config.evidence_cache_dir,
        lock_sha,
    )

    summaries: list[Stage1Summary] = []
    ran_names: list[str] = []
    for spec in exp_specs:
        summary, _ = await run_single_experiment_async(
            spec,
            questions=questions,
            locked_bundles=locked_bundles,
            evidence_lock_sha256=lock_sha,
            config=config,
            stage3_dir=stage3_dir,
            mock_mode=mock_mode,
        )
        summaries.append(summary)
        ran_names.append(spec["name"])

    rows, winner = compare_experiments(
        stage3_dir=stage3_dir,
        dataset_path=config.dataset_path,
        ab_config_path=ab_config_path,
        prod_config_path=prod_config_path,
        experiment_names=None,  # Include all completed experiments in stage3_dir
    )
    logger.info(
        "Generated %s and %s (Winner: %s across %d experiments)",
        stage3_dir / "ab_comparison.md",
        prod_config_path,
        winner.exp_name,
        len(rows),
    )
    return summaries, winner.exp_name


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 3 controlled A/B experiments on locked Stage 2 evidence bundles."
    )
    parser.add_argument("--ab-config", type=Path, default=DEFAULT_AB_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_STAGE3_OUTPUT_DIR)
    parser.add_argument("--prod-config", type=Path, default=DEFAULT_PROD_CONFIG_PATH)
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Subset of experiment names to run (default: all in config/ab_experiments.json).",
    )
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--mock", action="store_true", help="Offline dry-run with MockLLMClient.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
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
            strict_no_leakage=True,
        )
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    summaries, winner_name = asyncio.run(
        run_ab_suite_async(
            config,
            ab_config_path=args.ab_config,
            stage3_dir=args.output_dir,
            prod_config_path=args.prod_config,
            selected_experiments=args.experiments,
            mock_mode=args.mock,
        )
    )
    print("\n================ Stage 3 A/B Suite Finished ================")
    for s in summaries:
        print(
            f"- {s.experiment_name:22s} | ok={s.succeeded}/{s.total_questions} | "
            f"trunc={s.truncation_count} | cdf={s.cdf_passed}/{s.cdf_checked} | "
            f"tokens={s.total_tokens:,} | elapsed={s.total_elapsed_seconds:.1f}s"
        )
    print(f"Recommended Winner : {winner_name}")
    print(f"Comparison Report  : {args.output_dir / 'ab_comparison.md'}")
    print(f"Production Config  : {args.prod_config}")
    print("============================================================\n")
    return 0 if all(s.all_acceptance_criteria_passed for s in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
