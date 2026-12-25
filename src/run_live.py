"""Live tournament runner supporting both `--dry-run` and real Metaculus submission.

Features:
- Pulls currently open questions for `--tournament` (e.g. `bot-testing-area`, `minibench`).
- Idempotent duplicate skip: automatically skips questions already forecasted by this bot
  (before spending LLM tokens, and double-checked at submission time).
- Parallel live retrieval (`mode="live"`) + cheap-model (`DEEPSEEK_MODEL`) compression +
  production `TwoStageForecaster` (`deepseek-v4-pro` / `ENSEMBLE_MODELS`, binary-only
  Python Bayesian agent, and no-evidence humility shrinkage).
- Pre-submission strong CDF validation (`len(cdf) == len(scaling.continuous_range)` and
  adjacent bin increment <= 0.20).
- Two-step commit: POST forecast first, then POST private rationale comment (`is_private=True`),
  with server-state check before disconnect retries.
- Prints clear summary counters: `scanned / already_forecasted / submitted_ok / failed`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx

from src.cdf import resolve_target_cdf_length, validate_cdf
from src.config import (
    DEFAULT_PROD_CONFIG_PATH,
    AppConfig,
    load_config,
    resolve_prod_models,
)
from src.forecaster import TwoStageForecaster
from src.llm_client import LLMClientProtocol, MockLLMClient, OpenAICompatibleLLMClient
from src.metaculus_adapter import MetaculusAdapter
from src.notifier import TelegramNotifier
from src.retrieval import RetrievalPipeline
from src.sanitizer import sanitize_question
from src.schemas import (
    BinaryPrediction,
    DiscretePrediction,
    MC_SUM_TOLERANCE,
    MultipleChoicePrediction,
    NumericPrediction,
    PredictionRecord,
    RetrievalMode,
    SanitizedQuestion,
)

logger = logging.getLogger(__name__)

SUPPORTED_TYPES = ("binary", "numeric", "discrete", "multiple_choice")
KNOWN_TOURNAMENT_PROJECT_IDS: dict[str, int] = {
    "bot-testing-area": 32977,
}


@dataclass
class OpenQuestionEntry:
    question: SanitizedQuestion
    already_forecasted: bool = False


@dataclass
class LiveRunSummary:
    tournament: str
    dry_run: bool
    scanned: int
    already_forecasted: int
    submitted_ok: int
    failed: int
    items: list[dict[str, Any]]


def _post_has_my_active_forecast(post: dict[str, Any]) -> bool:
    q = post.get("question")
    if not isinstance(q, dict):
        return False
    my_fc = q.get("my_forecasts") or {}
    if not isinstance(my_fc, dict):
        return False
    latest = my_fc.get("latest")
    if isinstance(latest, dict):
        return latest.get("end_time") is None
    return bool(latest)


def normalize_metaculus_api_post(post: dict[str, Any]) -> Optional[SanitizedQuestion]:
    """Convert a live Metaculus `/api/posts/` item into a leak-free SanitizedQuestion.

    Strictly ignores `aggregations`, `community_prediction`, `my_forecasts`,
    `resolution`, and `actual_resolve_time`.
    """
    if not isinstance(post, dict):
        return None
    q = post.get("question")
    if not isinstance(q, dict):
        return None

    q_type = str(q.get("type") or "").strip().lower()
    if q_type not in SUPPORTED_TYPES:
        return None

    post_id = post.get("id") or q.get("post_id")
    question_id = q.get("id")
    if not post_id or not question_id:
        return None

    scaling_raw = q.get("scaling") or {}
    if not isinstance(scaling_raw, dict):
        scaling_raw = {}

    open_lo = bool(q.get("open_lower_bound", scaling_raw.get("open_lower_bound", False)))
    open_hi = bool(q.get("open_upper_bound", scaling_raw.get("open_upper_bound", False)))
    ioc = q.get("inbound_outcome_count") or scaling_raw.get("inbound_outcome_count")

    scaling_clean = {
        "range_min": scaling_raw.get("range_min"),
        "range_max": scaling_raw.get("range_max"),
        "nominal_min": scaling_raw.get("nominal_min"),
        "nominal_max": scaling_raw.get("nominal_max"),
        "zero_point": scaling_raw.get("zero_point"),
        "open_lower_bound": open_lo,
        "open_upper_bound": open_hi,
        "inbound_outcome_count": ioc,
        "continuous_range": scaling_raw.get("continuous_range"),
    }

    raw_options = q.get("options")
    clean_options: Optional[list[str]] = None
    if isinstance(raw_options, list) and raw_options:
        clean_options = [
            str(o.get("label") or o.get("name") or o) if isinstance(o, dict) else str(o)
            for o in raw_options
        ]

    slug = str(post.get("slug") or "").strip()
    url = (
        f"https://www.metaculus.com/questions/{int(post_id)}/{slug}/"
        if slug
        else f"https://www.metaculus.com/questions/{int(post_id)}/"
    )

    flat: dict[str, Any] = {
        "post_id": int(post_id),
        "question_id": int(question_id),
        "url": url,
        "title": str(post.get("title") or q.get("title") or f"Question #{post_id}").strip(),
        "type": q_type,
        "open_time": post.get("open_time") or q.get("open_time"),
        "scheduled_close_time": post.get("scheduled_close_time") or q.get("scheduled_close_time"),
        "description": str(q.get("description") or post.get("description") or ""),
        "resolution_criteria": str(q.get("resolution_criteria") or ""),
        "fine_print": str(q.get("fine_print") or ""),
        "unit": str(q.get("unit") or ""),
        "options": clean_options,
        "open_lower_bound": open_lo,
        "open_upper_bound": open_hi,
        "inbound_outcome_count": int(ioc) if ioc is not None else None,
        "scaling": scaling_clean,
        "question_weight": float(q.get("question_weight") or 1.0),
    }
    return sanitize_question(flat)


async def fetch_open_tournament_entries(
    *,
    api_base: str = "https://www.metaculus.com/api",
    token: str = "",
    tournament_slug: str = "bot-testing-area",
    project_id: Optional[int] = None,
    limit: int = 100,
    timeout_seconds: float = 20.0,
) -> list[OpenQuestionEntry]:
    """Fetch open questions and their `already_forecasted` flag from Metaculus."""
    headers = {
        "Accept": "application/json",
        "User-Agent": "MetaculusForecasterBot/1.0",
    }
    if token.strip():
        headers["Authorization"] = f"Token {token.strip()}"
    else:
        logger.warning(
            "METACULUS_TOKEN is empty; attempting unauthenticated public GET for %s.",
            tournament_slug,
        )

    eff_project_id = project_id
    if eff_project_id is None and tournament_slug in KNOWN_TOURNAMENT_PROJECT_IDS:
        eff_project_id = KNOWN_TOURNAMENT_PROJECT_IDS[tournament_slug]

    url = f"{api_base.rstrip('/')}/posts/"
    query_attempts: list[dict[str, Any]] = []
    if tournament_slug:
        query_attempts.append({"tournaments": tournament_slug, "statuses": "open", "limit": limit})
    if eff_project_id is not None:
        query_attempts.append({"tournaments": str(eff_project_id), "statuses": "open", "limit": limit})
        query_attempts.append({"projects": str(eff_project_id), "statuses": "open", "limit": limit})

    raw_posts: list[dict[str, Any]] = []
    last_error = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds), follow_redirects=True) as client:
        for params in query_attempts:
            try:
                resp = await client.get(url, headers=headers, params=params)
                if resp.status_code != 200:
                    last_error = f"GET {url} params={params} -> HTTP {resp.status_code}: {resp.text[:200]}"
                    continue
                data = resp.json()
                results = data.get("results") if isinstance(data, dict) else data
                if isinstance(results, list) and results:
                    raw_posts = results
                    logger.info(
                        "Fetched %d open post(s) from Metaculus using params=%s",
                        len(raw_posts),
                        params,
                    )
                    break
                last_error = f"GET {url} params={params} returned 0 open posts."
            except Exception as exc:
                last_error = f"GET {url} params={params} failed: {type(exc).__name__}: {exc}"

    if not raw_posts:
        logger.warning("No open posts fetched for tournament=%s (%s)", tournament_slug, last_error)
        return []

    entries: list[OpenQuestionEntry] = []
    seen_qids: set[int] = set()
    for post in raw_posts:
        sq = normalize_metaculus_api_post(post)
        if sq is not None and sq.question_id not in seen_qids:
            seen_qids.add(sq.question_id)
            entries.append(
                OpenQuestionEntry(
                    question=sq,
                    already_forecasted=_post_has_my_active_forecast(post),
                )
            )
    return entries


async def fetch_open_tournament_questions(
    *,
    api_base: str = "https://www.metaculus.com/api",
    token: str = "",
    tournament_slug: str = "bot-testing-area",
    project_id: Optional[int] = None,
    limit: int = 50,
    timeout_seconds: float = 20.0,
) -> list[SanitizedQuestion]:
    entries = await fetch_open_tournament_entries(
        api_base=api_base,
        token=token,
        tournament_slug=tournament_slug,
        project_id=project_id,
        limit=limit,
        timeout_seconds=timeout_seconds,
    )
    return [e.question for e in entries]


def select_diverse_questions(
    questions: list[SanitizedQuestion],
    limit: int = 4,
    *,
    priority_post_ids: Optional[list[int]] = None,
) -> list[SanitizedQuestion]:
    """Deterministically select up to `limit` questions maximizing type diversity."""
    entries = [OpenQuestionEntry(question=q, already_forecasted=False) for q in questions]
    picked = select_diverse_entries(entries, limit=limit, priority_post_ids=priority_post_ids)
    return [e.question for e in picked]


def select_diverse_entries(
    entries: list[OpenQuestionEntry],
    limit: int = 4,
    *,
    priority_post_ids: Optional[list[int]] = None,
) -> list[OpenQuestionEntry]:
    """Deterministically select up to `limit` entries maximizing question-type diversity."""
    ordered = sorted(entries, key=lambda e: e.question.post_id, reverse=True)
    picked: list[OpenQuestionEntry] = []
    seen_types: set[str] = set()
    seen_ids: set[int] = set()

    # Pass 0: honor explicitly requested priority post_ids first.
    if priority_post_ids:
        by_pid = {e.question.post_id: e for e in ordered}
        for pid in priority_post_ids:
            if len(picked) >= limit:
                break
            if pid in by_pid and by_pid[pid].question.question_id not in seen_ids:
                e = by_pid[pid]
                picked.append(e)
                seen_types.add(e.question.type)
                seen_ids.add(e.question.question_id)

    # Pass 1: one question per distinct question type.
    for e in ordered:
        if len(picked) >= limit:
            break
        if e.question.type not in seen_types and e.question.question_id not in seen_ids:
            picked.append(e)
            seen_types.add(e.question.type)
            seen_ids.add(e.question.question_id)

    # Pass 2: fill remaining slots deterministically.
    for e in ordered:
        if len(picked) >= limit:
            break
        if e.question.question_id not in seen_ids:
            picked.append(e)
            seen_ids.add(e.question.question_id)

    return picked


def _format_prediction_summary(q: SanitizedQuestion, rec: PredictionRecord) -> tuple[str, Optional[int]]:
    pred = rec.prediction
    if isinstance(pred, BinaryPrediction):
        return f"P(Yes)={pred.probability:.4f} (raw={pred.raw_probability})", None
    if isinstance(pred, MultipleChoicePrediction):
        top_items = sorted(pred.probabilities.items(), key=lambda kv: kv[1], reverse=True)
        parts = ", ".join(f"{k[:24]}={v:.3f}" for k, v in top_items[:4])
        return f"MC[{parts}] (sum={sum(pred.probabilities.values()):.6f})", None
    if isinstance(pred, (NumericPrediction, DiscretePrediction)):
        expected_len = resolve_target_cdf_length(q)
        max_step = max(pred.cdf[i + 1] - pred.cdf[i] for i in range(len(pred.cdf) - 1))
        med = pred.quantiles.get("0.5")
        p10 = pred.quantiles.get("0.1")
        p90 = pred.quantiles.get("0.9")
        return (
            f"med={med} [{p10}, {p90}] | cdf_len={len(pred.cdf)}/{expected_len} | "
            f"max_step={max_step:.4f} | cdf[0]={pred.cdf[0]:.4f}, cdf[-1]={pred.cdf[-1]:.4f}",
            len(pred.cdf),
        )
    return str(pred), None


def _build_private_comment_text(
    q: SanitizedQuestion,
    rec: PredictionRecord,
    *,
    has_verified_live_evidence: bool,
    external_sources: list[str],
) -> str:
    pred_summary, _ = _format_prediction_summary(q, rec)
    lines = [
        f"### Automated Forecast Summary ({rec.model})",
        f"- **Prediction**: {pred_summary}",
        f"- **Verified Live Evidence**: `{has_verified_live_evidence}`",
    ]
    if external_sources:
        lines.append("- **Live Sources**: " + "; ".join(external_sources[:5]))
    if rec.agent_python_executed:
        lines.append("- **Binary Python Bayesian Check**: Executed")
    if rec.humility_shrunk:
        lines.append("- **Humility Shrinkage**: Applied (no verified external live evidence)")
    if rec.criteria_checks:
        lines.append("- **Criteria Audit**: " + " | ".join(rec.criteria_checks[:3]))
    lines.append("")
    lines.append("### Reasoning")
    lines.append(rec.prediction.reasoning.strip())
    return "\n".join(lines).strip()


async def run_live_tournament_async(
    config: AppConfig,
    *,
    mode: RetrievalMode = "live",
    dry_run: bool = False,
    tournament: str = "bot-testing-area",
    project_id: Optional[int] = None,
    max_questions: int = 20,
    priority_post_ids: Optional[list[int]] = None,
    mock_mode: bool = False,
    entries_override: Optional[list[OpenQuestionEntry]] = None,
    llm_client: Optional[LLMClientProtocol] = None,
    adapter: Optional[MetaculusAdapter] = None,
    prod_config_path: Path = DEFAULT_PROD_CONFIG_PATH,
) -> LiveRunSummary:
    """Pull open questions -> skip already forecasted -> retrieve -> forecast -> validate -> submit."""
    if not dry_run and not mock_mode and not config.metaculus_token.strip():
        raise RuntimeError("METACULUS_TOKEN is required for real submission (or pass --dry-run).")

    if entries_override is not None:
        all_entries = list(entries_override)
    else:
        all_entries = await fetch_open_tournament_entries(
            api_base=config.metaculus_api_base,
            token=config.metaculus_token,
            tournament_slug=tournament,
            project_id=project_id,
            limit=max(50, max_questions * 3),
        )

    selected = select_diverse_entries(
        all_entries,
        limit=max_questions,
        priority_post_ids=priority_post_ids,
    )
    scanned = len(selected)

    if scanned == 0:
        return LiveRunSummary(
            tournament=tournament,
            dry_run=dry_run,
            scanned=0,
            already_forecasted=0,
            submitted_ok=0,
            failed=0,
            items=[],
        )

    prod_models = resolve_prod_models(config, prod_config_path=prod_config_path)
    models = [f"mock-{m}" for m in prod_models] if mock_mode else prod_models
    prod_max_tokens = config.strong_max_tokens
    prod_timeout = config.strong_timeout_seconds
    if prod_config_path.exists():
        try:
            pdata = json.loads(prod_config_path.read_text(encoding="utf-8"))
            fc_cfg = pdata.get("forecasting") or {}
            prod_max_tokens = int(fc_cfg.get("max_tokens", prod_max_tokens))
            prod_timeout = float(fc_cfg.get("timeout_seconds", prod_timeout))
        except Exception:
            pass

    owned_client: Optional[OpenAICompatibleLLMClient] = None
    if llm_client is None:
        if mock_mode:
            llm_client = MockLLMClient(model=models[0])
        else:
            owned_client = OpenAICompatibleLLMClient(config)
            llm_client = owned_client

    mc_adapter = adapter or MetaculusAdapter(
        api_base=config.metaculus_api_base,
        token=config.metaculus_token,
        dry_run=dry_run,
    )
    retrieval = RetrievalPipeline(
        llm_client=llm_client,
        config=config,
        offline_mode=mock_mode,
        mode=mode,
    )
    forecaster = TwoStageForecaster(
        llm_client=llm_client,
        config=config,
        models=models,
        samples_per_model=1,
        max_tokens=prod_max_tokens,
        timeout_seconds=prod_timeout,
        enable_python_agent=False,
        enable_binary_py_agent=config.enable_binary_py_agent,
        experiment_name=f"{mode}_{'dry_run' if dry_run else 'submit'}",
    )

    sem = asyncio.Semaphore(config.max_concurrency)

    async def _process_one(idx: int, entry: OpenQuestionEntry) -> tuple[int, dict[str, Any]]:
        q = entry.question
        # Fast idempotent skip before spending LLM tokens!
        already_done = entry.already_forecasted
        if not already_done and not dry_run and config.metaculus_token.strip():
            try:
                already_done = await asyncio.to_thread(
                    mc_adapter.has_existing_forecast, q.post_id, q.question_id
                )
            except Exception as exc:
                logger.warning("Pre-check has_existing_forecast failed for #%d: %s", q.post_id, exc)

        if already_done:
            logger.info("[SKIP] #%d (qid=%d, type=%s) already forecasted by bot.", q.post_id, q.question_id, q.type)
            return idx, {
                "post_id": q.post_id,
                "question_id": q.question_id,
                "type": q.type,
                "title": q.title,
                "url": q.url,
                "status": "already_forecasted",
                "skipped_duplicate": True,
                "submitted": False,
                "validation_ok": True,
                "validation_errors": [],
                "total_seconds": 0.0,
            }

        async with sem:
            t0 = time.perf_counter()
            try:
                bundle, _, _ = await retrieval.build_or_load_bundle(q, refresh_cache=True, mode=mode)
                t_ret = time.perf_counter() - t0

                t1 = time.perf_counter()
                rec = await forecaster.aforecast_with_evidence(q, bundle)
                t_fc = time.perf_counter() - t1

                # Strong pre-submission validation
                validation_errors: list[str] = []
                pred = rec.prediction
                if isinstance(pred, BinaryPrediction):
                    if not (config.prob_min - 1e-9 <= pred.probability <= config.prob_max + 1e-9):
                        validation_errors.append(f"Binary prob {pred.probability} out of bounds")
                elif isinstance(pred, MultipleChoicePrediction):
                    if abs(sum(pred.probabilities.values()) - 1.0) >= MC_SUM_TOLERANCE:
                        validation_errors.append("MC probabilities do not sum to 1.0")
                elif isinstance(pred, (NumericPrediction, DiscretePrediction)):
                    expected_len = resolve_target_cdf_length(q)
                    ok_cdf, cdf_errs = validate_cdf(
                        pred.cdf,
                        open_lower_bound=q.open_lower_bound,
                        open_upper_bound=q.open_upper_bound,
                        expected_len=expected_len,
                        max_step=0.20,
                    )
                    if not ok_cdf:
                        validation_errors.extend(cdf_errs)

                external_items = [
                    f"{it.source_name}: {it.title}"
                    for it in bundle.items
                    if it.category != "question_embedded_context"
                ]
                comment_text = _build_private_comment_text(
                    q,
                    rec,
                    has_verified_live_evidence=bundle.has_verified_live_evidence,
                    external_sources=external_items,
                )

                if validation_errors:
                    raise ValueError(f"Validation failed: {'; '.join(validation_errors)}")

                receipt = await asyncio.to_thread(
                    mc_adapter.submit_forecast,
                    post_id=q.post_id,
                    question_id=q.question_id,
                    prediction=rec.prediction,
                    comment_text=comment_text,
                    is_private=True,
                    skip_if_exists=True,
                    open_lower_bound=q.open_lower_bound,
                    open_upper_bound=q.open_upper_bound,
                    question=q,
                )
                total_s = time.perf_counter() - t0
                pred_summary, cdf_len = _format_prediction_summary(q, rec)
                fetched_sources = [
                    {
                        "source_name": st.source_name,
                        "status": st.status,
                        "item_count": st.item_count,
                        "note": st.note,
                    }
                    for st in bundle.source_statuses
                ]

                if receipt.skipped_duplicate:
                    status_str = "already_forecasted"
                elif receipt.dry_run:
                    status_str = "dry_run_ok"
                elif receipt.submitted:
                    status_str = "submitted_ok"
                else:
                    status_str = "failed"

                return idx, {
                    "post_id": q.post_id,
                    "question_id": q.question_id,
                    "type": q.type,
                    "title": q.title,
                    "url": q.url,
                    "status": status_str,
                    "skipped_duplicate": receipt.skipped_duplicate,
                    "submitted": receipt.submitted,
                    "forecast_submitted": receipt.forecast_submitted,
                    "comment_submitted": receipt.comment_submitted,
                    "is_private_comment": receipt.is_private_comment,
                    "models": models,
                    "compression_model": config.deepseek_model,
                    "retrieval_mode": bundle.retrieval_mode,
                    "has_verified_live_evidence": bundle.has_verified_live_evidence,
                    "source_statuses": fetched_sources,
                    "external_items": external_items,
                    "agent_python_executed": rec.agent_python_executed,
                    "humility_shrunk": rec.humility_shrunk,
                    "prediction_summary": pred_summary,
                    "cdf_length": cdf_len,
                    "expected_cdf_length": resolve_target_cdf_length(q)
                    if q.type in ("numeric", "discrete")
                    else None,
                    "retrieval_seconds": round(t_ret, 2),
                    "forecast_seconds": round(t_fc, 2),
                    "total_seconds": round(total_s, 2),
                    "llm_succeeded": rec.llm_succeeded,
                    "parse_method": rec.parse_method,
                    "tokens": rec.usage.total_tokens + bundle.compression_usage.total_tokens,
                    "validation_ok": True,
                    "validation_errors": [],
                    "warnings": bundle.warnings + rec.warnings,
                    "reasoning_preview": pred.reasoning.replace("\n", " ")[:320],
                    "submission_message": receipt.message,
                }
            except Exception as exc:
                total_s = time.perf_counter() - t0
                logger.exception("Failed processing post_id=%d qid=%d", q.post_id, q.question_id)
                return idx, {
                    "post_id": q.post_id,
                    "question_id": q.question_id,
                    "type": q.type,
                    "title": q.title,
                    "url": q.url,
                    "status": "failed",
                    "skipped_duplicate": False,
                    "submitted": False,
                    "validation_ok": False,
                    "validation_errors": [f"{type(exc).__name__}: {exc}"],
                    "total_seconds": round(total_s, 2),
                }

    try:
        raw = await asyncio.gather(
            *[asyncio.create_task(_process_one(i, entry)) for i, entry in enumerate(selected)]
        )
    finally:
        if owned_client is not None:
            await owned_client.aclose()

    raw.sort(key=lambda x: x[0])
    items = [item for _, item in raw]
    already_forecasted = sum(1 for it in items if it["status"] == "already_forecasted")
    submitted_ok = sum(1 for it in items if it["status"] in ("submitted_ok", "dry_run_ok"))
    failed = sum(1 for it in items if it["status"] == "failed")

    return LiveRunSummary(
        tournament=tournament,
        dry_run=dry_run,
        scanned=scanned,
        already_forecasted=already_forecasted,
        submitted_ok=submitted_ok,
        failed=failed,
        items=items,
    )


async def run_live_dry_run_async(
    config: AppConfig,
    *,
    mode: RetrievalMode = "live",
    dry_run: bool = True,
    tournament_slug: str = "bot-testing-area",
    project_id: Optional[int] = 32977,
    limit: int = 4,
    mock_mode: bool = False,
    questions_override: Optional[list[SanitizedQuestion]] = None,
    llm_client: Optional[LLMClientProtocol] = None,
    prod_config_path: Path = DEFAULT_PROD_CONFIG_PATH,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning per-question result dicts."""
    entries_override = (
        [OpenQuestionEntry(question=q, already_forecasted=False) for q in questions_override]
        if questions_override is not None
        else None
    )
    summary = await run_live_tournament_async(
        config,
        mode=mode,
        dry_run=dry_run,
        tournament=tournament_slug,
        project_id=project_id,
        max_questions=limit,
        mock_mode=mock_mode,
        entries_override=entries_override,
        llm_client=llm_client,
        prod_config_path=prod_config_path,
    )
    return summary.items


def print_live_report(summary: LiveRunSummary) -> None:
    mode_tag = "DRY-RUN" if summary.dry_run else "LIVE SUBMIT"
    print(f"\n================ Metaculus Live Run ({mode_tag}) ================")
    print(f"Tournament : {summary.tournament}")
    for i, r in enumerate(summary.items, 1):
        print(
            f"\n[{i}/{len(summary.items)}] #{r['post_id']} (qid={r['question_id']}) "
            f"[{r['type']}] status={r['status']} | {r['title']}"
        )
        if r["status"] == "already_forecasted":
            print("  -> Already forecasted by this bot; skipped cleanly.")
            continue
        if r["status"] == "failed":
            print(f"  -> FAILED: {r.get('validation_errors')}")
            continue
        print(f"  URL                        : {r['url']}")
        print(f"  Models                     : forecast={r['models']} | compress={r['compression_model']}")
        print(f"  has_verified_live_evidence : {r['has_verified_live_evidence']} (mode={r['retrieval_mode']})")
        print("  Sources                    :")
        for st in r["source_statuses"]:
            print(
                f"    - {st['source_name']:30s} | status={st['status']:28s} | "
                f"items={st['item_count']} | {st['note'][:100]}"
            )
        if r["external_items"]:
            print("  External Evidence Items    :")
            for ext in r["external_items"][:6]:
                print(f"    * {ext[:120]}")
        print(f"  Binary Py-Agent Executed   : {r['agent_python_executed']} | Humility Shrunk: {r['humility_shrunk']}")
        print(f"  Final Prediction           : {r['prediction_summary']}")
        print(f"  CDF Length                 : {r['cdf_length']} (expected={r['expected_cdf_length']})")
        print(
            f"  Submission                 : submitted={r['submitted']} "
            f"(forecast={r.get('forecast_submitted')}, private_comment={r.get('comment_submitted')}, "
            f"is_private={r.get('is_private_comment')}) | {r.get('submission_message')}"
        )
        print(
            f"  Elapsed                    : total={r['total_seconds']:.2f}s "
            f"(retrieve={r['retrieval_seconds']:.2f}s, forecast={r['forecast_seconds']:.2f}s) | tokens={r['tokens']}"
        )
        print(f"  Reasoning Preview          : {r['reasoning_preview']}")

    print("\n--------------------------------------------------------------------")
    print(
        f"RUN COUNTERS | scanned={summary.scanned} | "
        f"already_forecasted={summary.already_forecasted} | "
        f"submitted_ok={summary.submitted_ok} | "
        f"failed={summary.failed}"
    )
    print("====================================================================\n")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live retrieval + production forecaster + idempotent Metaculus submission."
    )
    parser.add_argument("--mode", choices=["live", "backtest"], default="live")
    parser.add_argument(
        "--tournament",
        "--tournament-slug",
        dest="tournament",
        default="bot-testing-area",
        help="Tournament slug or ID (e.g. bot-testing-area, minibench).",
    )
    parser.add_argument(
        "--project-id",
        type=int,
        default=None,
        help="Optional numeric Metaculus project/tournament ID fallback.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Forecast and validate payloads without submitting to Metaculus.",
    )
    parser.add_argument(
        "--max-questions",
        "--limit",
        dest="max_questions",
        type=int,
        default=4,
        help="Maximum number of open questions to process per run.",
    )
    parser.add_argument(
        "--post-ids",
        nargs="*",
        type=int,
        default=None,
        help="Optional post IDs to prioritize in selection.",
    )
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument(
        "--notify-always",
        action="store_true",
        default=False,
        help="Always send Telegram notification even when submitted_ok==0 and failed==0.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save run summary JSON.")
    parser.add_argument("--mock", action="store_true", help="Offline mock run without external LLM/API calls.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    notifier = TelegramNotifier()
    try:
        config = load_config(
            require_api_key=not args.mock,
            max_concurrency=args.concurrency,
            strict_no_leakage=(args.mode != "live"),
        )
        notifier = TelegramNotifier(
            bot_token=config.telegram_bot_token,
            chat_id=config.telegram_chat_id,
        )
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        notifier.notify_exception(tournament=args.tournament, dry_run=args.dry_run, error=exc)
        return 2

    try:
        summary = asyncio.run(
            run_live_tournament_async(
                config,
                mode=args.mode,
                dry_run=args.dry_run,
                tournament=args.tournament,
                project_id=args.project_id,
                max_questions=args.max_questions,
                priority_post_ids=args.post_ids,
                mock_mode=args.mock,
            )
        )
    except Exception as exc:
        logger.exception("Unhandled exception in live tournament runner")
        notifier.notify_exception(tournament=args.tournament, dry_run=args.dry_run, error=exc)
        raise

    print_live_report(summary)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(
                {
                    "tournament": summary.tournament,
                    "dry_run": summary.dry_run,
                    "scanned": summary.scanned,
                    "already_forecasted": summary.already_forecasted,
                    "submitted_ok": summary.submitted_ok,
                    "failed": summary.failed,
                    "items": summary.items,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    notifier.notify_run(summary, notify_always=args.notify_always)
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
