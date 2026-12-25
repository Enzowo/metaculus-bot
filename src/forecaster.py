"""Minimal question-type-dispatched forecaster for Stage 1 architecture validation."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import re
import statistics
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from src.cdf import _standardize_cdf, quantiles_to_cdf, resolve_target_cdf_length
from src.config import AppConfig, resolve_prod_models
from src.llm_client import (
    DEFAULT_LLM_HARD_TIMEOUT_SECONDS,
    LLMClientProtocol,
    extract_json_object,
    extract_multiple_choice_fallback,
    extract_probability_fallback,
    extract_quantiles_fallback,
    normalize_probability_value,
)
from src.sanitizer import assert_no_forbidden_fields
from src.schemas import (
    BaseRateEstimate,
    BinaryPrediction,
    DiscretePrediction,
    EnsembleMemberSummary,
    EvidenceBundle,
    ForecastPayload,
    MultipleChoicePrediction,
    NumericPrediction,
    PredictionRecord,
    SanitizedQuestion,
    ScalingSpec,
    TokenUsage,
)

logger = logging.getLogger(__name__)

TARGET_QUANTILES: tuple[float, ...] = (0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9)
MAGNITUDE_RATIO_THRESHOLD: float = 100.0
DEFAULT_BATCH_CONCURRENCY: int = 3
NO_EVIDENCE_KEEP_WEIGHT: float = 0.75
NO_EVIDENCE_UNIFORM_WEIGHT: float = 0.25

SYSTEM_PROMPT = (
    "You are a calibrated probabilistic forecaster participating in the Metaculus FutureEval "
    "benchmark. Use ONLY the question information provided in the prompt (no external tools). "
    "Think concisely about base rates, resolution criteria, and key uncertainties, then output "
    "strictly valid JSON matching the requested schema."
)


def clamp_probability(p: float, prob_min: float, prob_max: float) -> float:
    return min(max(float(p), prob_min), prob_max)


def normalize_multiple_choice_probs(
    raw_probs: dict[str, float],
    options: list[str],
    prob_min: float,
    prob_max: float,
) -> dict[str, float]:
    """Align, clip to [effective_min, prob_max], and normalize MC probabilities to sum to 1."""
    n = len(options)
    if n == 0:
        raise ValueError("Multiple-choice question has no options.")

    # Match keys case-insensitively and strip whitespace.
    lower_map = {k.strip().lower(): v for k, v in raw_probs.items()}
    values: list[float] = []
    for opt in options:
        val = raw_probs.get(opt)
        if val is None:
            val = lower_map.get(opt.strip().lower())
        if val is None or not math.isfinite(float(val)) or float(val) < 0:
            values.append(1.0 / n)
        else:
            norm = normalize_probability_value(float(val))
            values.append(norm if norm is not None else 1.0 / n)

    total = sum(values)
    if total <= 0.0:
        values = [1.0 / n] * n
    else:
        values = [v / total for v in values]

    # Ensure box constraints [eff_min, eff_max] are feasible for sum == 1.
    eff_min = min(prob_min, 0.5 / n)
    eff_max = max(prob_max, (1.0 / n) + 1e-6)
    eff_max = min(eff_max, 1.0 - (n - 1) * eff_min)

    # Project onto {p : eff_min <= p_i <= eff_max, sum(p) = 1.0} via water-filling.
    lo_lam = eff_min - max(values) - 1.0
    hi_lam = eff_max - min(values) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo_lam + hi_lam)
        s = sum(min(max(v + mid, eff_min), eff_max) for v in values)
        if s < 1.0:
            lo_lam = mid
        else:
            hi_lam = mid
    lam = 0.5 * (lo_lam + hi_lam)
    projected = [min(max(v + lam, eff_min), eff_max) for v in values]

    # Final exact renormalization guard.
    p_sum = sum(projected)
    projected = [v / p_sum for v in projected]
    return {opt: round(p, 8) for opt, p in zip(options, projected)}


def _base_question_block(question: SanitizedQuestion) -> str:
    parts = [
        f"QUESTION_TYPE: {question.type}",
        f"Title: {question.title}",
    ]
    if question.open_time or question.scheduled_close_time:
        parts.append(
            f"Forecast Window: open_time={question.open_time} | "
            f"scheduled_close_time={question.scheduled_close_time}"
        )
    if question.description:
        parts.append(f"Background:\n{question.description}")
    if question.resolution_criteria:
        parts.append(f"Resolution Criteria:\n{question.resolution_criteria}")
    if question.fine_print:
        parts.append(f"Fine Print:\n{question.fine_print}")
    return "\n\n".join(parts)


def _build_messages(question: SanitizedQuestion) -> list[dict[str, str]]:
    base = _base_question_block(question)

    if question.type == "binary":
        instruction = (
            "Return ONLY a JSON object with keys:\n"
            '- "reasoning": concise rationale string (2-5 sentences)\n'
            '- "probability": float between 0 and 1 representing P(Yes)\n'
            'Example: {"reasoning": "...", "probability": 0.35}'
        )
    elif question.type == "multiple_choice":
        options = question.options or []
        instruction = (
            f"OPTIONS_JSON: {json.dumps(options, ensure_ascii=False)}\n\n"
            "Assign a probability to EVERY option above so they sum to 1.0. "
            "Use the EXACT option strings as JSON keys.\n"
            "Return ONLY a JSON object with keys:\n"
            '- "reasoning": concise rationale string (2-5 sentences)\n'
            '- "probabilities": object mapping each exact option string to a float in (0, 1)\n'
        )
    else:
        s = question.scaling
        r_min = s.range_min if s.range_min is not None else s.nominal_min
        r_max = s.range_max if s.range_max is not None else s.nominal_max
        unit = question.unit or "(unspecified)"
        discrete_note = (
            f"This is a DISCRETE question (inbound_outcome_count={question.inbound_outcome_count}). "
            if question.type == "discrete"
            else "This is a continuous NUMERIC question. "
        )
        instruction = (
            f"{discrete_note}\n"
            f"RANGE_BOUNDS: min={r_min} max={r_max}\n"
            f"Nominal Range: [{s.nominal_min}, {s.nominal_max}] | Unit: {unit}\n"
            f"Open Lower Bound: {question.open_lower_bound} | Open Upper Bound: {question.open_upper_bound}\n"
            "CRITICAL: Express all quantile values in the EXACT raw numeric scale of RANGE_BOUNDS "
            f"[{r_min}, {r_max}] (do NOT abbreviate millions/thousands unless the range itself is abbreviated).\n\n"
            "Return ONLY a JSON object with keys:\n"
            '- "reasoning": concise rationale string (2-5 sentences)\n'
            '- "quantiles": object with keys "0.1", "0.2", "0.4", "0.5", "0.6", "0.8", "0.9" '
            "mapping to monotonically non-decreasing numeric values.\n"
            'Example: {"reasoning": "...", "quantiles": {"0.1": 10, "0.2": 12, "0.4": 15, "0.5": 17, "0.6": 19, "0.8": 22, "0.9": 25}}'
        )

    user_prompt = f"{base}\n\n---\n{instruction}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _extract_reasoning(parsed_json: Optional[dict[str, Any]], raw_text: str, reasoning_content: str) -> str:
    if parsed_json:
        r = parsed_json.get("reasoning") or parsed_json.get("rationale") or parsed_json.get("explanation")
        if isinstance(r, str) and r.strip():
            return r.strip()
    if reasoning_content and reasoning_content.strip():
        return reasoning_content.strip()[:2000]
    if raw_text and raw_text.strip():
        return raw_text.strip()[:2000]
    return "Fallback prediction generated after empty model reasoning."


def _default_quantiles_for_question(question: SanitizedQuestion) -> dict[float, float]:
    s = question.scaling
    r_min = s.range_min if s.range_min is not None else (s.nominal_min if s.nominal_min is not None else 0.0)
    r_max = s.range_max if s.range_max is not None else (s.nominal_max if s.nominal_max is not None else 1.0)
    if r_max <= r_min:
        r_min, r_max = 0.0, 1.0
    span = r_max - r_min
    return {q: r_min + q * span for q in TARGET_QUANTILES}


def _extract_raw_quantiles(
    parsed_json: Optional[dict[str, Any]],
    raw_text: str,
) -> tuple[dict[float, float], str]:
    """Extract raw {percentile: value} pairs from parsed JSON or text fallback."""
    raw_quantiles: dict[float, float] = {}
    parse_method = "json"

    if parsed_json is not None:
        q_obj = parsed_json.get("quantiles") or parsed_json.get("percentiles")
        if isinstance(q_obj, dict):
            for k, v in q_obj.items():
                try:
                    p = float(str(k).strip().lstrip("pPqQ").rstrip("%"))
                    if p > 1.0 and p <= 100.0:
                        p /= 100.0
                    val = float(str(v).replace(",", "").strip())
                    if 0.0 < p < 1.0 and math.isfinite(val):
                        raw_quantiles[round(p, 4)] = val
                except (TypeError, ValueError):
                    continue

    if len(raw_quantiles) < 2:
        fallback_q = extract_quantiles_fallback(raw_text)
        if fallback_q:
            raw_quantiles = fallback_q
            parse_method = "regex_fallback"

    return raw_quantiles, parse_method


def check_quantile_magnitude_mismatch(
    quantiles: dict[float, float],
    scaling: ScalingSpec,
    *,
    ratio_threshold: float = MAGNITUDE_RATIO_THRESHOLD,
) -> Optional[str]:
    """Return a diagnostic message if all predicted quantiles differ from [range_min, range_max] by >100x."""
    if not quantiles:
        return None
    r_min = scaling.range_min if scaling.range_min is not None else scaling.nominal_min
    r_max = scaling.range_max if scaling.range_max is not None else scaling.nominal_max
    if r_min is None or r_max is None:
        return None

    range_abs_max = max(abs(float(r_min)), abs(float(r_max)))
    if range_abs_max <= 0.0:
        return None

    abs_vals = [abs(float(v)) for v in quantiles.values() if math.isfinite(float(v))]
    if not abs_vals:
        return None

    # Same-sign range (e.g. [10, 10000] or [750e6, 1050e6]): compare against min(|r_min|, |r_max|)
    # to avoid false positives on wide positive ranges while catching unit-scaled predictions.
    if (r_min > 0 and r_max > 0) or (r_min < 0 and r_max < 0):
        lower_ref = min(abs(float(r_min)), abs(float(r_max)))
    else:
        # Zero-crossing or zero-anchored range (e.g. [-49500, 150500]): compare against overall scale.
        lower_ref = range_abs_max

    max_q_abs = max(abs_vals)
    min_q_abs = min(abs_vals)

    if lower_ref > 0.0 and max_q_abs * ratio_threshold < lower_ref:
        ratio = lower_ref / max(max_q_abs, 1e-12)
        return (
            f"All predicted quantiles (max |q|={max_q_abs:g}) are >{ratio_threshold:g}x smaller than "
            f"question range [{r_min:g}, {r_max:g}] (ratio≈{ratio:.1f}x)."
        )

    if min_q_abs > range_abs_max * ratio_threshold:
        ratio = min_q_abs / range_abs_max
        return (
            f"All predicted quantiles (min |q|={min_q_abs:g}) are >{ratio_threshold:g}x larger than "
            f"question range [{r_min:g}, {r_max:g}] (ratio≈{ratio:.1f}x)."
        )

    return None


def _build_magnitude_retry_messages(
    base_messages: list[dict[str, str]],
    question: SanitizedQuestion,
    bad_quantiles: dict[float, float],
    mismatch_msg: str,
) -> list[dict[str, str]]:
    """Append an explicit unit & raw-magnitude correction instruction for 1-time retry."""
    s = question.scaling
    r_min = s.range_min if s.range_min is not None else s.nominal_min
    r_max = s.range_max if s.range_max is not None else s.nominal_max
    unit = question.unit or "(unspecified)"
    correction = (
        "\n\nCRITICAL MAGNITUDE WARNING — 请检查单位与原始量级！\n"
        f"你上一次给出的分位数 {json.dumps(bad_quantiles, ensure_ascii=False)} 与题目区间 "
        f"[{r_min}, {r_max}]（单位: {unit}）存在超过 100 倍的量级偏差：{mismatch_msg}\n"
        f"请检查单位与原始量级，不要省略千/万/百万等数量级（例如不要把 -150,000 写成 -150），"
        f"严格按照 [{r_min}, {r_max}] 的原始数值尺度重新输出有效的 JSON 分位数对象。"
    )
    out = [dict(m) for m in base_messages]
    if out and out[-1].get("role") == "user":
        out[-1]["content"] = out[-1].get("content", "") + correction
    else:
        out.append({"role": "user", "content": correction.strip()})
    return out


class MinimalForecaster:
    """Dispatches sanitized questions by type and produces validated PredictionRecords."""

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        config: AppConfig,
        *,
        timeout_seconds: Optional[float] = None,
        question_timeout_seconds: Optional[float] = None,
    ) -> None:
        self._llm = llm_client
        self._config = config
        self._timeout_seconds = float(
            timeout_seconds
            if timeout_seconds is not None
            else (config.timeout_seconds or DEFAULT_LLM_HARD_TIMEOUT_SECONDS)
        )
        self._question_timeout_seconds = float(
            question_timeout_seconds
            if question_timeout_seconds is not None
            else config.question_timeout_seconds
        )

    async def _acomplete_with_timeout(
        self,
        messages: list[dict[str, str]],
        *,
        deadline: float,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Any:
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            raise asyncio.TimeoutError(
                f"Question total timeout budget ({self._question_timeout_seconds:.1f}s) exceeded."
            )
        call_timeout = min(self._timeout_seconds, remaining)
        return await asyncio.wait_for(
            self._llm.acomplete(
                messages,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_seconds=call_timeout,
            ),
            timeout=call_timeout,
        )

    async def aforecast(self, question: SanitizedQuestion) -> PredictionRecord:
        if not isinstance(question, SanitizedQuestion):
            raise TypeError(
                "MinimalForecaster only accepts SanitizedQuestion; call sanitize_question() first."
            )
        assert_no_forbidden_fields(question)

        messages = _build_messages(question)
        warnings: list[str] = []
        started = time.perf_counter()
        deadline = started + self._question_timeout_seconds

        llm_succeeded = True
        try:
            resp = await self._acomplete_with_timeout(messages, deadline=deadline)
            raw_text = resp.content
            reasoning_content = resp.reasoning_content
            model_name = resp.model
            usage = resp.usage
            retries = resp.retries
            latency = time.perf_counter() - started
        except Exception as exc:
            llm_succeeded = False
            logger.exception(
                "LLM call failed for question_id=%s (%s); using safe fallback.",
                question.question_id,
                question.type,
            )
            warnings.append(f"LLM call failed ({type(exc).__name__}: {exc}); used safe fallback prior.")
            raw_text = ""
            reasoning_content = f"Fallback prior used because LLM call failed: {exc}"
            model_name = self._llm.model
            usage = TokenUsage()
            retries = getattr(exc, "retries", 0)
            latency = time.perf_counter() - started

        # Magnitude sanity check + 1-time retry for numeric/discrete predictions.
        if llm_succeeded and question.type in ("numeric", "discrete"):
            parsed_initial = extract_json_object(raw_text)
            if parsed_initial is None and reasoning_content:
                parsed_initial = extract_json_object(reasoning_content)
            raw_q, _ = _extract_raw_quantiles(parsed_initial, raw_text or reasoning_content)
            mismatch_msg = (
                check_quantile_magnitude_mismatch(raw_q, question.scaling)
                if len(raw_q) >= 2
                else None
            )
            if mismatch_msg is not None:
                warnings.append(f"Magnitude mismatch intercepted: {mismatch_msg}")
                if deadline - time.perf_counter() > 0.0:
                    retry_msgs = _build_magnitude_retry_messages(messages, question, raw_q, mismatch_msg)
                    try:
                        retry_resp = await self._acomplete_with_timeout(retry_msgs, deadline=deadline)
                        raw_text = retry_resp.content
                        reasoning_content = retry_resp.reasoning_content
                        model_name = retry_resp.model or model_name
                        usage = _add_usage(usage, retry_resp.usage)
                        retries += 1 + retry_resp.retries
                        latency = time.perf_counter() - started
                        warnings.append("Retried once with unit/magnitude correction prompt.")
                    except Exception as exc:
                        retries += 1 + getattr(exc, "retries", 0)
                        latency = time.perf_counter() - started
                        warnings.append(
                            f"Magnitude correction retry failed ({type(exc).__name__}: {exc}); kept initial output."
                        )
                else:
                    warnings.append(
                        f"Question timeout budget ({self._question_timeout_seconds:.1f}s) exceeded; "
                        "skipped magnitude correction retry."
                    )

        return self._build_record(
            question=question,
            raw_text=raw_text,
            reasoning_content=reasoning_content,
            model_name=model_name,
            usage=usage,
            retries=retries,
            llm_succeeded=llm_succeeded,
            latency=latency,
            warnings=warnings,
        )

    async def aforecast_batch(
        self,
        questions: Sequence[SanitizedQuestion],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[PredictionRecord]:
        """Batch-forecast sanitized questions with asyncio.Semaphore concurrency control."""
        limit = max(
            1,
            int(
                max_concurrency
                if max_concurrency is not None
                else (self._config.max_concurrency or DEFAULT_BATCH_CONCURRENCY)
            ),
        )
        sem = asyncio.Semaphore(limit)

        async def _run_one(idx: int, q: SanitizedQuestion) -> tuple[int, PredictionRecord]:
            async with sem:
                rec = await self.aforecast(q)
                return idx, rec

        results = await asyncio.gather(
            *[asyncio.create_task(_run_one(i, q)) for i, q in enumerate(questions)]
        )
        results.sort(key=lambda item: item[0])
        return [rec for _, rec in results]

    def forecast(self, question: SanitizedQuestion) -> PredictionRecord:
        if not isinstance(question, SanitizedQuestion):
            raise TypeError(
                "MinimalForecaster only accepts SanitizedQuestion; call sanitize_question() first."
            )
        assert_no_forbidden_fields(question)

        messages = _build_messages(question)
        warnings: list[str] = []
        started = time.perf_counter()
        deadline = started + self._question_timeout_seconds

        llm_succeeded = True
        try:
            call_timeout = min(self._timeout_seconds, max(0.1, deadline - time.perf_counter()))
            resp = self._llm.complete(messages, timeout_seconds=call_timeout)
            raw_text = resp.content
            reasoning_content = resp.reasoning_content
            model_name = resp.model
            usage = resp.usage
            retries = resp.retries
            latency = time.perf_counter() - started
        except Exception as exc:
            llm_succeeded = False
            logger.exception(
                "LLM call failed for question_id=%s (%s); using safe fallback.",
                question.question_id,
                question.type,
            )
            warnings.append(f"LLM call failed ({type(exc).__name__}: {exc}); used safe fallback prior.")
            raw_text = ""
            reasoning_content = f"Fallback prior used because LLM call failed: {exc}"
            model_name = self._llm.model
            usage = TokenUsage()
            retries = getattr(exc, "retries", 0)
            latency = time.perf_counter() - started

        if llm_succeeded and question.type in ("numeric", "discrete"):
            parsed_initial = extract_json_object(raw_text)
            if parsed_initial is None and reasoning_content:
                parsed_initial = extract_json_object(reasoning_content)
            raw_q, _ = _extract_raw_quantiles(parsed_initial, raw_text or reasoning_content)
            mismatch_msg = (
                check_quantile_magnitude_mismatch(raw_q, question.scaling)
                if len(raw_q) >= 2
                else None
            )
            if mismatch_msg is not None:
                warnings.append(f"Magnitude mismatch intercepted: {mismatch_msg}")
                remaining = deadline - time.perf_counter()
                if remaining > 0.0:
                    retry_msgs = _build_magnitude_retry_messages(messages, question, raw_q, mismatch_msg)
                    try:
                        retry_resp = self._llm.complete(
                            retry_msgs,
                            timeout_seconds=min(self._timeout_seconds, remaining),
                        )
                        raw_text = retry_resp.content
                        reasoning_content = retry_resp.reasoning_content
                        model_name = retry_resp.model or model_name
                        usage = _add_usage(usage, retry_resp.usage)
                        retries += 1 + retry_resp.retries
                        latency = time.perf_counter() - started
                        warnings.append("Retried once with unit/magnitude correction prompt.")
                    except Exception as exc:
                        retries += 1 + getattr(exc, "retries", 0)
                        latency = time.perf_counter() - started
                        warnings.append(
                            f"Magnitude correction retry failed ({type(exc).__name__}: {exc}); kept initial output."
                        )
                else:
                    warnings.append(
                        f"Question timeout budget ({self._question_timeout_seconds:.1f}s) exceeded; "
                        "skipped magnitude correction retry."
                    )

        return self._build_record(
            question=question,
            raw_text=raw_text,
            reasoning_content=reasoning_content,
            model_name=model_name,
            usage=usage,
            retries=retries,
            llm_succeeded=llm_succeeded,
            latency=latency,
            warnings=warnings,
        )

    def _build_record(
        self,
        *,
        question: SanitizedQuestion,
        raw_text: str,
        reasoning_content: str,
        model_name: str,
        usage: TokenUsage,
        retries: int,
        llm_succeeded: bool,
        latency: float,
        warnings: list[str],
    ) -> PredictionRecord:
        parsed_json = extract_json_object(raw_text)
        reasoning = _extract_reasoning(parsed_json, raw_text, reasoning_content)

        if question.type == "binary":
            payload, parse_method = self._parse_binary(parsed_json, raw_text, reasoning, warnings)
        elif question.type == "multiple_choice":
            payload, parse_method = self._parse_multiple_choice(
                question, parsed_json, raw_text, reasoning, warnings
            )
        elif question.type in ("numeric", "discrete"):
            payload, parse_method = self._parse_continuous(
                question, parsed_json, raw_text, reasoning, warnings
            )
        else:
            raise ValueError(f"Unsupported question type: {question.type}")

        return PredictionRecord(
            post_id=question.post_id,
            question_id=question.question_id,
            title=question.title,
            question_type=question.type,
            prediction=payload,
            model=model_name,
            latency_seconds=round(latency, 4),
            usage=usage,
            retries=retries,
            llm_succeeded=llm_succeeded,
            parse_method=parse_method,
            warnings=warnings,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

    def _parse_binary(
        self,
        parsed_json: Optional[dict[str, Any]],
        raw_text: str,
        reasoning: str,
        warnings: list[str],
    ) -> tuple[BinaryPrediction, str]:
        raw_prob: Optional[float] = None
        parse_method = "json"

        if parsed_json is not None:
            for key in ("probability", "prob", "p_yes", "yes_probability"):
                if key in parsed_json:
                    try:
                        val = parsed_json[key]
                        if isinstance(val, str):
                            val = float(val.replace("%", "").strip())
                        raw_prob = normalize_probability_value(float(val))
                    except (TypeError, ValueError):
                        raw_prob = None
                    if raw_prob is not None:
                        break

        if raw_prob is None:
            raw_prob = extract_probability_fallback(raw_text)
            if raw_prob is not None:
                parse_method = "regex_fallback"
                warnings.append("Binary probability parsed via regex fallback.")

        if raw_prob is None:
            raw_prob = 0.5
            parse_method = "prior_fallback"
            warnings.append("Could not parse binary probability; fell back to 0.5.")

        clamped = clamp_probability(raw_prob, self._config.prob_min, self._config.prob_max)
        if abs(clamped - raw_prob) > 1e-9:
            warnings.append(
                f"Clamped binary probability from {raw_prob:.4f} to [{self._config.prob_min}, {self._config.prob_max}] -> {clamped:.4f}."
            )

        return (
            BinaryPrediction(
                probability=round(clamped, 6),
                raw_probability=round(raw_prob, 6),
                reasoning=reasoning,
            ),
            parse_method,
        )

    def _parse_multiple_choice(
        self,
        question: SanitizedQuestion,
        parsed_json: Optional[dict[str, Any]],
        raw_text: str,
        reasoning: str,
        warnings: list[str],
    ) -> tuple[MultipleChoicePrediction, str]:
        options = question.options or []
        raw_probs: Optional[dict[str, float]] = None
        parse_method = "json"

        if parsed_json is not None:
            candidate = parsed_json.get("probabilities") or parsed_json.get("options")
            if isinstance(candidate, dict):
                extracted: dict[str, float] = {}
                for k, v in candidate.items():
                    try:
                        fv = float(str(v).replace("%", "").strip())
                        norm = normalize_probability_value(fv)
                        if norm is not None:
                            extracted[str(k)] = norm
                    except (TypeError, ValueError):
                        continue
                if extracted:
                    raw_probs = extracted

        if raw_probs is None:
            raw_probs = extract_multiple_choice_fallback(raw_text, options)
            if raw_probs:
                parse_method = "regex_fallback"
                warnings.append("Multiple-choice probabilities parsed via regex fallback.")

        if not raw_probs:
            raw_probs = {opt: 1.0 / len(options) for opt in options}
            parse_method = "prior_fallback"
            warnings.append("Could not parse multiple-choice probabilities; fell back to uniform.")

        normalized = normalize_multiple_choice_probs(
            raw_probs,
            options=options,
            prob_min=self._config.prob_min,
            prob_max=self._config.prob_max,
        )

        return (
            MultipleChoicePrediction(
                probabilities=normalized,
                raw_probabilities=raw_probs,
                reasoning=reasoning,
            ),
            parse_method,
        )

    def _parse_continuous(
        self,
        question: SanitizedQuestion,
        parsed_json: Optional[dict[str, Any]],
        raw_text: str,
        reasoning: str,
        warnings: list[str],
    ) -> tuple[NumericPrediction | DiscretePrediction, str]:
        raw_quantiles, parse_method = _extract_raw_quantiles(parsed_json, raw_text)
        if parse_method == "regex_fallback":
            warnings.append("Quantiles parsed via regex fallback.")

        if len(raw_quantiles) < 2:
            raw_quantiles = _default_quantiles_for_question(question)
            parse_method = "prior_fallback"
            warnings.append("Could not parse quantiles; fell back to uniform range quantiles.")

        target_len = resolve_target_cdf_length(question)
        cdf, cdf_warnings = quantiles_to_cdf(
            raw_quantiles,
            scaling=question.scaling,
            open_lower_bound=question.open_lower_bound,
            open_upper_bound=question.open_upper_bound,
            target_len=target_len,
        )
        warnings.extend(cdf_warnings)

        # Keep quantiles sorted cleanly as string keys for Pydantic schema.
        sorted_ps = sorted(raw_quantiles.keys())
        sorted_vs = sorted(raw_quantiles.values())
        clean_quantiles = {f"{p:g}": v for p, v in zip(sorted_ps, sorted_vs)}

        if question.type == "discrete":
            return (
                DiscretePrediction(
                    quantiles=clean_quantiles,
                    cdf=cdf,
                    inbound_outcome_count=question.inbound_outcome_count,
                    reasoning=reasoning,
                ),
                parse_method,
            )
        return (
            NumericPrediction(
                quantiles=clean_quantiles,
                cdf=cdf,
                reasoning=reasoning,
            ),
            parse_method,
        )


# ---------------------------------------------------------------------------
# Stage 2: Two-Stage Reasoning (Blind Base Rate P0 -> Evidence Update) + Ensemble
# ---------------------------------------------------------------------------

STAGE2A_SYSTEM_PROMPT = (
    "You are a calibrated superforecaster performing Stage 1 (Blind Base Rate / Outside View). "
    "You have NOT seen the detailed evidence bundle yet. Based ONLY on the question title, "
    "time horizon, reference class, and scale/options, give a well-calibrated prior estimate P0. "
    "Keep reasoning concise and output strictly valid JSON."
)

STAGE2B_SYSTEM_PROMPT = (
    "You are a calibrated superforecaster performing Stage 2 (Evidence Update & Criteria Audit). "
    "Start from the Stage 1 outside-view prior P0, update incrementally using ONLY the verified "
    "pre-cutoff evidence summary, and explicitly audit resolution_criteria & fine_print "
    "(timezone, units, scale, open/closed bounds, inclusion/exclusion rules). "
    "Avoid overconfidence when evidence has gaps; keep tails sufficiently wide for open bounds. "
    "Keep reasoning concise and output strictly valid JSON."
)


def apply_no_evidence_humility_shrinkage(
    question: SanitizedQuestion,
    payload: ForecastPayload,
    *,
    prob_min: float,
    prob_max: float,
    warnings: list[str],
    keep_weight: float = NO_EVIDENCE_KEEP_WEIGHT,
) -> tuple[ForecastPayload, bool]:
    """Shrink binary and multiple-choice predictions toward uniform when live evidence is missing.

    Formula: `final_p = 0.75 * raw_p + 0.25 * uniform_p`, followed by `[prob_min, prob_max]`
    clamping and (for MC) sum-to-1 normalization. Numeric and discrete CDFs are left untouched.
    """
    uniform_weight = 1.0 - keep_weight

    if question.type == "binary" and isinstance(payload, BinaryPrediction):
        raw_p = payload.raw_probability if payload.raw_probability is not None else payload.probability
        blended = keep_weight * float(raw_p) + uniform_weight * 0.5
        clamped = clamp_probability(blended, prob_min, prob_max)
        warnings.append(
            f"No verified live evidence: applied humility shrinkage to binary P "
            f"({raw_p:.4f} -> 0.75*raw + 0.25*0.5 = {blended:.4f}, clamped={clamped:.4f})."
        )
        return (
            BinaryPrediction(
                probability=round(clamped, 6),
                raw_probability=round(float(raw_p), 6),
                reasoning=payload.reasoning,
            ),
            True,
        )

    if question.type == "multiple_choice" and isinstance(payload, MultipleChoicePrediction):
        options = question.options or list(payload.probabilities.keys())
        n = len(options)
        if n == 0:
            return payload, False
        uniform_p = 1.0 / n

        # Reconstruct aligned, un-clamped raw distribution summing to 1.0 before shrinkage.
        source_map = payload.raw_probabilities if payload.raw_probabilities else payload.probabilities
        lower_map = {k.strip().lower(): v for k, v in source_map.items()}
        aligned_vals: list[float] = []
        for opt in options:
            val = source_map.get(opt)
            if val is None:
                val = lower_map.get(opt.strip().lower())
            if val is None or not math.isfinite(float(val)) or float(val) < 0.0:
                aligned_vals.append(uniform_p)
            else:
                norm = normalize_probability_value(float(val))
                aligned_vals.append(norm if norm is not None else uniform_p)
        total = sum(aligned_vals)
        raw_aligned = [v / total for v in aligned_vals] if total > 0.0 else [uniform_p] * n

        blended_map = {
            opt: keep_weight * rp + uniform_weight * uniform_p
            for opt, rp in zip(options, raw_aligned)
        }
        final_probs = normalize_multiple_choice_probs(
            blended_map,
            options=options,
            prob_min=prob_min,
            prob_max=prob_max,
        )
        warnings.append(
            f"No verified live evidence: applied humility shrinkage (0.75*raw + 0.25*{uniform_p:.4f}) "
            f"across {n} multiple-choice options and renormalized within [{prob_min}, {prob_max}]."
        )
        return (
            MultipleChoicePrediction(
                probabilities=final_probs,
                raw_probabilities=payload.raw_probabilities,
                reasoning=payload.reasoning,
            ),
            True,
        )

    return payload, False


def _format_evidence_for_prompt(bundle: EvidenceBundle) -> str:
    s = bundle.summary
    lines = [
        f"Domain: {s.domain}",
        f"Retrieval Mode: {bundle.retrieval_mode} | Has Verified Live Evidence: {bundle.has_verified_live_evidence}",
        f"Strict Time Cutoff: < {bundle.scheduled_close_time} (strict_no_leakage={bundle.strict_no_leakage})",
        f"Compressed Summary: {s.compressed_summary}",
    ]
    if s.official_resolution_urls:
        lines.append("Official Resolution URLs: " + ", ".join(s.official_resolution_urls[:4]))
    if s.key_facts:
        lines.append("Key Facts:\n" + "\n".join(f"- {f}" for f in s.key_facts[:6]))
    if s.baseline_metrics:
        lines.append("Baseline Metrics:\n" + "\n".join(f"- {m}" for m in s.baseline_metrics[:4]))
    if s.key_dates_and_deadlines:
        lines.append("Key Dates & Deadlines:\n" + "\n".join(f"- {d}" for d in s.key_dates_and_deadlines[:4]))
    if s.resolution_edge_cases:
        lines.append("Resolution Edge Cases:\n" + "\n".join(f"- {e}" for e in s.resolution_edge_cases[:4]))
    if s.information_gaps:
        lines.append("Information Gaps (account for uncertainty!):\n" + "\n".join(f"- {g}" for g in s.information_gaps[:3]))

    # Include verified external live/historical data snippets concisely.
    ext_items = [it for it in bundle.items if it.category != "question_embedded_context"]
    if ext_items:
        lines.append(
            "Verified External Evidence:\n"
            + "\n".join(
                f"- [{it.source_name} | {it.published_at}] {it.title}: {it.snippet[:550]}"
                for it in ext_items[:6]
            )
        )
    return "\n".join(lines)


def _build_blind_base_rate_messages(question: SanitizedQuestion) -> list[dict[str, str]]:
    """Stage 2A prompt: strictly excludes evidence_bundle and fine-grained inside view."""
    header = [
        "STAGE_MODE: blind_base_rate",
        f"QUESTION_TYPE: {question.type}",
        f"Title: {question.title}",
        f"Forecast Window: open_time={question.open_time} | scheduled_close_time={question.scheduled_close_time}",
    ]
    if question.type == "binary":
        body = (
            "Estimate an outside-view base-rate probability P0 for YES based on historical reference "
            "classes and the short time horizon until resolution.\n"
            "Return ONLY a JSON object with keys:\n"
            '- "reference_class": 1 sentence describing the reference class\n'
            '- "reasoning": 2-3 concise sentences\n'
            '- "probability": float in (0, 1)'
        )
    elif question.type == "multiple_choice":
        options = question.options or []
        body = (
            f"OPTIONS_JSON: {json.dumps(options, ensure_ascii=False)}\n"
            "Estimate an outside-view prior probability distribution P0 across every exact option string.\n"
            "Return ONLY a JSON object with keys:\n"
            '- "reference_class": 1 sentence describing the reference class\n'
            '- "reasoning": 2-3 concise sentences\n'
            '- "probabilities": object mapping each exact option string to a float in (0, 1) summing to 1.0'
        )
    else:
        s = question.scaling
        r_min = s.range_min if s.range_min is not None else s.nominal_min
        r_max = s.range_max if s.range_max is not None else s.nominal_max
        body = (
            f"RANGE_BOUNDS: min={r_min} max={r_max}\n"
            f"Nominal Range: [{s.nominal_min}, {s.nominal_max}] | Unit: {question.unit or '(unspecified)'}\n"
            f"Open Lower Bound: {question.open_lower_bound} | Open Upper Bound: {question.open_upper_bound}\n"
            "Estimate a wide, well-calibrated outside-view quantile prior P0 in the EXACT raw scale of RANGE_BOUNDS.\n"
            "Return ONLY a JSON object with keys:\n"
            '- "reference_class": 1 sentence describing the historical reference class\n'
            '- "reasoning": 2-3 concise sentences\n'
            '- "quantiles": object with keys "0.1", "0.2", "0.4", "0.5", "0.6", "0.8", "0.9" '
            "mapping to monotonically non-decreasing numbers."
        )

    return [
        {"role": "system", "content": STAGE2A_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(header) + "\n\n---\n" + body},
    ]


def _build_evidence_update_messages(
    question: SanitizedQuestion,
    p0: BaseRateEstimate,
    bundle: EvidenceBundle,
) -> list[dict[str, str]]:
    """Stage 2B prompt: combines P0 + compressed evidence bundle + resolution_criteria & fine_print audit."""
    p0_repr: dict[str, Any] = {"reference_class": p0.reference_class}
    if p0.probability is not None:
        p0_repr["probability"] = p0.probability
    if p0.probabilities is not None:
        p0_repr["probabilities"] = p0.probabilities
    if p0.quantiles is not None:
        p0_repr["quantiles"] = p0.quantiles

    sections = [
        "STAGE_MODE: evidence_update",
        f"QUESTION_TYPE: {question.type}",
        f"Title: {question.title}",
        f"Forecast Window: open_time={question.open_time} | scheduled_close_time={question.scheduled_close_time}",
        f"=== STAGE 1 BLIND BASE RATE (P0) ===\n{json.dumps(p0_repr, ensure_ascii=False)}",
        f"=== VERIFIED PRE-CUTOFF EVIDENCE BUNDLE ===\n{_format_evidence_for_prompt(bundle)}",
        f"=== EXACT RESOLUTION CRITERIA (AUDIT CAREFULLY) ===\n{question.resolution_criteria or '(none)'}",
        f"=== EXACT FINE PRINT (AUDIT TIMEZONE / UNIT / BOUNDS) ===\n{question.fine_print or '(none)'}",
    ]

    if question.type == "binary":
        instruction = (
            "Update from P0 using the verified pre-cutoff evidence and criteria audit. "
            "Do NOT become overconfident when live post-open data is missing.\n"
            "Return ONLY a JSON object with keys:\n"
            '- "criteria_checks": list of 2-3 concise strings verifying deadline/timezone/source/edge-cases\n'
            '- "reasoning": 3-5 concise sentences explaining how you updated from P0 to final probability\n'
            '- "probability": float in (0, 1) for P(Yes)'
        )
    elif question.type == "multiple_choice":
        options = question.options or []
        instruction = (
            f"OPTIONS_JSON: {json.dumps(options, ensure_ascii=False)}\n"
            "Update from P0 using the verified pre-cutoff evidence and criteria audit. "
            "Keep non-trivial probability on plausible alternatives/Other when uncertainty remains.\n"
            "Return ONLY a JSON object with keys:\n"
            '- "criteria_checks": list of 2-3 concise strings verifying exact option definitions & mutual exclusivity\n'
            '- "reasoning": 3-5 concise sentences explaining the update from P0\n'
            '- "probabilities": object mapping EVERY exact option string to a float in (0, 1) summing to 1.0'
        )
    else:
        s = question.scaling
        r_min = s.range_min if s.range_min is not None else s.nominal_min
        r_max = s.range_max if s.range_max is not None else s.nominal_max
        discrete_note = (
            f"DISCRETE question (inbound_outcome_count={question.inbound_outcome_count}). "
            if question.type == "discrete"
            else "Continuous NUMERIC question. "
        )
        instruction = (
            f"{discrete_note}\n"
            f"RANGE_BOUNDS: min={r_min} max={r_max}\n"
            f"Nominal Range: [{s.nominal_min}, {s.nominal_max}] | Unit: {question.unit or '(unspecified)'}\n"
            f"Open Lower Bound: {question.open_lower_bound} | Open Upper Bound: {question.open_upper_bound}\n"
            "CRITICAL: Express all quantiles in the EXACT raw numeric scale of RANGE_BOUNDS. "
            "Avoid overly narrow intervals; when open_lower_bound or open_upper_bound is True, "
            "consider realistic tail/out-of-bound surprise risk!\n"
            "Return ONLY a JSON object with keys:\n"
            '- "criteria_checks": list of 2-3 concise strings verifying unit/scale/timezone/open-vs-closed bounds\n'
            '- "reasoning": 3-5 concise sentences explaining the update from P0 and uncertainty width\n'
            '- "quantiles": object with keys "0.1", "0.2", "0.4", "0.5", "0.6", "0.8", "0.9" '
            "mapping to monotonically non-decreasing numbers."
        )

    return [
        {"role": "system", "content": STAGE2B_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections) + "\n\n---\n" + instruction},
    ]


def _add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
    )


def _extract_criteria_checks(parsed_json: Optional[dict[str, Any]]) -> list[str]:
    if not parsed_json:
        return []
    raw = parsed_json.get("criteria_checks")
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()][:5]
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return []


_SAFE_PY_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

_FORBIDDEN_CODE_PATTERNS = (
    "__import__",
    "open(",
    "exec(",
    "eval(",
    "compile(",
    "globals(",
    "locals(",
    "getattr(",
    "setattr(",
    "delattr(",
    "__subclasses__",
    "__bases__",
    "__globals__",
    "import ",
)


def run_safe_python_calc(code: str) -> tuple[bool, str]:
    """Execute a short pure-math Python verification snippet in a restricted sandbox."""
    snippet = code.strip()
    if not snippet:
        return False, "Empty Python snippet."
    if len(snippet) > 3000:
        return False, "Python snippet exceeded 3000-character safety limit."
    low = snippet.lower()
    for bad in _FORBIDDEN_CODE_PATTERNS:
        if bad in low:
            return False, f"Blocked forbidden token in Python sandbox: {bad!r}"

    env_globals: dict[str, Any] = {
        "__builtins__": _SAFE_PY_BUILTINS,
        "math": math,
        "statistics": statistics,
    }
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            exec(snippet, env_globals, env_globals)
    except Exception as exc:
        return False, f"Python execution error: {type(exc).__name__}: {exc}"

    output = buf.getvalue().strip()
    if not output:
        # Expose final numeric variables if nothing was printed.
        scalars = {
            k: v
            for k, v in env_globals.items()
            if k not in ("__builtins__", "math", "statistics")
            and isinstance(v, (int, float, list, dict))
        }
        output = json.dumps(scalars, ensure_ascii=False)[:800] if scalars else "(no output)"
    return True, output[:1200]


def _extract_python_block(text: str) -> Optional[str]:
    m = re.search(r"```python\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


def _build_agent_python_messages(
    question: SanitizedQuestion,
    p0: BaseRateEstimate,
    bundle: EvidenceBundle,
) -> list[dict[str, str]]:
    """Ask the model for a short pure-Python quantitative/Bayesian verification snippet."""
    base_msgs = _build_evidence_update_messages(question, p0, bundle)
    if question.type == "binary":
        addon = (
            "\n\nAGENT_MODE: python_verification\n"
            "Before giving your final binary probability, write a SHORT pure-Python Bayesian update script (<= 20 lines) "
            "in a ```python ... ``` block using ONLY `math` and `statistics` (NO `import` statements, NO I/O). "
            "Start from the Stage 1 prior P0, convert to prior odds `odds0 = p0 / (1 - p0)`, multiply by explicit "
            "likelihood ratios for each key verified evidence piece, convert back to posterior probability "
            "`p_post = odds_post / (1 + odds_post)`, and `print(...)` the step-by-step Bayesian update."
        )
    else:
        addon = (
            "\n\nAGENT_MODE: python_verification\n"
            "Before giving your final forecast, write a SHORT pure-Python calculation script (<= 20 lines) "
            "in a ```python ... ``` block using ONLY `math` and `statistics` (NO `import` statements, NO I/O). "
            "Compute concrete sanity checks strictly from the evidence above (e.g., daily rate * remaining days, "
            "base-rate odds update, normal/IQR quantile spread, or open-bound tail probability) and `print(...)` the results."
        )
    return [
        base_msgs[0],
        {"role": "user", "content": base_msgs[1]["content"] + addon},
    ]


class TwoStageForecaster(MinimalForecaster):
    """Stage 2/3/Live forecaster: Blind Base-Rate (P0) -> Evidence Update + Binary Py Agent + Ensemble."""

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        config: AppConfig,
        *,
        models: Optional[list[str]] = None,
        samples_per_model: Optional[int] = None,
        max_tokens: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        question_timeout_seconds: Optional[float] = None,
        disagreement_shrinkage_k: Optional[float] = None,
        max_format_retries: int = 1,
        enable_python_agent: bool = False,
        enable_binary_py_agent: Optional[bool] = None,
        experiment_name: Optional[str] = None,
    ) -> None:
        super().__init__(
            llm_client=llm_client,
            config=config,
            timeout_seconds=timeout_seconds,
            question_timeout_seconds=question_timeout_seconds,
        )
        self._models = models if models else resolve_prod_models(config)
        self._samples_per_model = (
            samples_per_model if samples_per_model is not None else 1
        )
        self._max_tokens = max_tokens if max_tokens is not None else config.max_tokens
        self._disagreement_shrinkage_k = disagreement_shrinkage_k
        self._max_format_retries = max(0, max_format_retries)
        self._enable_python_agent = enable_python_agent
        self._enable_binary_py_agent = (
            config.enable_binary_py_agent
            if enable_binary_py_agent is None
            else bool(enable_binary_py_agent)
        )
        self._experiment_name = experiment_name

    def _parse_base_rate(
        self,
        question: SanitizedQuestion,
        raw_text: str,
        reasoning_content: str,
    ) -> BaseRateEstimate:
        parsed_json = extract_json_object(raw_text)
        if parsed_json is None and reasoning_content:
            parsed_json = extract_json_object(reasoning_content)
        ref_class = ""
        if parsed_json and isinstance(parsed_json.get("reference_class"), str):
            ref_class = parsed_json["reference_class"].strip()
        reasoning = _extract_reasoning(parsed_json, raw_text, reasoning_content)
        tmp_warnings: list[str] = []

        if question.type == "binary":
            pred, pm = self._parse_binary(parsed_json, raw_text or reasoning_content, reasoning, tmp_warnings)
            return BaseRateEstimate(
                question_type="binary",
                reference_class=ref_class,
                probability=pred.probability,
                reasoning=reasoning,
                parse_method=pm,
            )
        if question.type == "multiple_choice":
            pred_mc, pm = self._parse_multiple_choice(
                question, parsed_json, raw_text or reasoning_content, reasoning, tmp_warnings
            )
            return BaseRateEstimate(
                question_type="multiple_choice",
                reference_class=ref_class,
                probabilities=pred_mc.probabilities,
                reasoning=reasoning,
                parse_method=pm,
            )
        pred_c, pm = self._parse_continuous(
            question, parsed_json, raw_text or reasoning_content, reasoning, tmp_warnings
        )
        return BaseRateEstimate(
            question_type=question.type,
            reference_class=ref_class,
            quantiles=pred_c.quantiles,
            reasoning=reasoning,
            parse_method=pm,
        )

    async def _run_single_member(
        self,
        question: SanitizedQuestion,
        bundle: EvidenceBundle,
        *,
        model_name: str,
        sample_index: int,
        deadline: Optional[float] = None,
    ) -> tuple[
        ForecastPayload,
        BaseRateEstimate,
        list[str],
        EnsembleMemberSummary,
        int,
        list[str],
        bool,
        Optional[str],
    ]:
        member_warnings: list[str] = []
        total_usage = TokenUsage()
        total_retries = 0
        format_retries = 0
        member_truncated = False
        member_started = time.perf_counter()
        eff_deadline = (
            deadline if deadline is not None else (member_started + self._question_timeout_seconds)
        )
        llm_ok = True
        agent_executed = False
        agent_calc_output: Optional[str] = None

        # Slightly diversify temperature across ensemble samples for genuine variance reduction.
        temp = min(self._config.temperature + 0.12 * sample_index, 0.7)

        # --- Stage 2A: Blind Base Rate P0 (never sees evidence_bundle) ---
        p0_messages = _build_blind_base_rate_messages(question)
        p0_raw = ""
        p0_rc = ""
        try:
            resp_p0 = await self._acomplete_with_timeout(
                p0_messages,
                deadline=eff_deadline,
                model=model_name,
                max_tokens=self._max_tokens,
                temperature=temp,
            )
            p0_raw = resp_p0.content
            p0_rc = resp_p0.reasoning_content
            total_usage = _add_usage(total_usage, resp_p0.usage)
            total_retries += resp_p0.retries
            if resp_p0.finish_reason == "length":
                member_truncated = True
                member_warnings.append(f"[{model_name}#{sample_index}] Stage 2A hit max_tokens ({self._max_tokens}).")
        except Exception as exc:
            llm_ok = False
            total_retries += getattr(exc, "retries", 0)
            member_warnings.append(f"[{model_name}#{sample_index}] Stage 2A P0 failed: {exc}")
        p0 = self._parse_base_rate(question, p0_raw, p0_rc)
        if question.type in ("numeric", "discrete") and p0.quantiles:
            p0_q_float = {float(k): float(v) for k, v in p0.quantiles.items()}
            p0_mismatch = check_quantile_magnitude_mismatch(p0_q_float, question.scaling)
            if p0_mismatch is not None:
                member_warnings.append(
                    f"[{model_name}#{sample_index}] Stage 2A P0 magnitude mismatch cleared: {p0_mismatch}"
                )
                p0.quantiles = None

        # --- Optional Agent Python Verification Step ---
        # By default (ENABLE_BINARY_PY_AGENT=true), enabled ONLY for `binary` questions
        # to perform Bayesian odds updates without narrowing numeric/discrete/MC distributions.
        should_run_py_agent = self._enable_python_agent or (
            self._enable_binary_py_agent and question.type == "binary"
        )
        if should_run_py_agent:
            if eff_deadline - time.perf_counter() <= 0.0:
                member_warnings.append(
                    f"[{model_name}#{sample_index}] Question timeout budget exceeded; skipped Python verification step."
                )
            else:
                try:
                    py_msgs = _build_agent_python_messages(question, p0, bundle)
                    resp_py = await self._acomplete_with_timeout(
                        py_msgs,
                        deadline=eff_deadline,
                        model=model_name,
                        max_tokens=self._max_tokens,
                        temperature=0.1,
                    )
                    total_usage = _add_usage(total_usage, resp_py.usage)
                    total_retries += resp_py.retries
                    code_block = _extract_python_block(resp_py.content) or _extract_python_block(
                        resp_py.reasoning_content
                    )
                    if code_block:
                        ok_py, out_py = run_safe_python_calc(code_block)
                        agent_executed = ok_py
                        agent_calc_output = out_py
                        if not ok_py:
                            member_warnings.append(f"[{model_name}#{sample_index}] Python sandbox: {out_py}")
                except Exception as exc:
                    member_warnings.append(f"[{model_name}#{sample_index}] Agent Python step failed: {exc}")

        # --- Stage 2B: Evidence Update & Criteria Audit (with format/truncation retry) ---
        p1_messages = _build_evidence_update_messages(question, p0, bundle)
        if agent_calc_output:
            p1_messages = [
                p1_messages[0],
                {
                    "role": "user",
                    "content": p1_messages[1]["content"]
                    + f"\n\n=== PYTHON VERIFICATION OUTPUT (LOCKED EVIDENCE ONLY) ===\n{agent_calc_output}",
                },
            ]

        p1_raw = ""
        p1_rc = ""
        parsed_json: Optional[dict[str, Any]] = None
        cur_max_tokens = self._max_tokens
        for f_attempt in range(self._max_format_retries + 1):
            if eff_deadline - time.perf_counter() <= 0.0:
                if f_attempt == 0:
                    llm_ok = False
                member_warnings.append(
                    f"[{model_name}#{sample_index}] Question timeout budget ({self._question_timeout_seconds:.1f}s) "
                    f"exceeded before Stage 2B attempt {f_attempt + 1}; degrading gracefully."
                )
                break
            attempt_msgs = p1_messages
            if f_attempt > 0:
                format_retries += 1
                cur_max_tokens = min(max(cur_max_tokens * 2, 8192), 16384)
                attempt_msgs = [
                    p1_messages[0],
                    {
                        "role": "user",
                        "content": p1_messages[1]["content"]
                        + "\n\nIMPORTANT: Keep your thinking brief and output ONLY the final valid JSON object immediately.",
                    },
                ]
            try:
                resp_p1 = await self._acomplete_with_timeout(
                    attempt_msgs,
                    deadline=eff_deadline,
                    model=model_name,
                    max_tokens=cur_max_tokens,
                    temperature=temp,
                )
                p1_raw = resp_p1.content
                p1_rc = resp_p1.reasoning_content
                total_usage = _add_usage(total_usage, resp_p1.usage)
                total_retries += resp_p1.retries
                parsed_json = extract_json_object(p1_raw)
                if parsed_json is None and p1_rc:
                    parsed_json = extract_json_object(p1_rc)
                is_len_trunc = resp_p1.finish_reason == "length"
                if parsed_json is not None and not is_len_trunc:
                    member_truncated = False if f_attempt > 0 else member_truncated
                    break
                if is_len_trunc and f_attempt == self._max_format_retries:
                    member_truncated = True
                    member_warnings.append(
                        f"[{model_name}#{sample_index}] Stage 2B truncated at max_tokens={cur_max_tokens}."
                    )
                elif parsed_json is not None:
                    # Truncated reasoning but valid JSON recovered; retry once if allowed.
                    if f_attempt == self._max_format_retries:
                        member_truncated = is_len_trunc
                        break
            except Exception as exc:
                llm_ok = False
                total_retries += getattr(exc, "retries", 0)
                member_warnings.append(f"[{model_name}#{sample_index}] Stage 2B update failed: {exc}")
                break

        # --- Magnitude sanity check + 1-time retry for numeric/discrete predictions ---
        if llm_ok and question.type in ("numeric", "discrete"):
            parse_source_check = p1_raw or p1_rc
            raw_q, _ = _extract_raw_quantiles(parsed_json, parse_source_check)
            mismatch_msg = (
                check_quantile_magnitude_mismatch(raw_q, question.scaling)
                if len(raw_q) >= 2
                else None
            )
            if mismatch_msg is not None:
                member_warnings.append(
                    f"[{model_name}#{sample_index}] Magnitude mismatch intercepted: {mismatch_msg}"
                )
                if eff_deadline - time.perf_counter() > 0.0:
                    retry_msgs = _build_magnitude_retry_messages(p1_messages, question, raw_q, mismatch_msg)
                    format_retries += 1
                    try:
                        resp_mag = await self._acomplete_with_timeout(
                            retry_msgs,
                            deadline=eff_deadline,
                            model=model_name,
                            max_tokens=cur_max_tokens,
                            temperature=temp,
                        )
                        p1_raw = resp_mag.content
                        p1_rc = resp_mag.reasoning_content
                        total_usage = _add_usage(total_usage, resp_mag.usage)
                        total_retries += 1 + resp_mag.retries
                        parsed_json = extract_json_object(p1_raw)
                        if parsed_json is None and p1_rc:
                            parsed_json = extract_json_object(p1_rc)
                        member_warnings.append(
                            f"[{model_name}#{sample_index}] Retried once with unit/magnitude correction prompt."
                        )
                    except Exception as exc:
                        total_retries += 1 + getattr(exc, "retries", 0)
                        member_warnings.append(
                            f"[{model_name}#{sample_index}] Magnitude correction retry failed: {exc}"
                        )
                else:
                    member_warnings.append(
                        f"[{model_name}#{sample_index}] Question timeout budget exceeded; skipped magnitude correction retry."
                    )

        reasoning = _extract_reasoning(parsed_json, p1_raw, p1_rc)
        criteria_checks = _extract_criteria_checks(parsed_json)

        parse_source = p1_raw or p1_rc
        if question.type == "binary":
            payload: ForecastPayload
            payload, parse_method = self._parse_binary(parsed_json, parse_source, reasoning, member_warnings)
            member_summary = EnsembleMemberSummary(
                model=model_name,
                sample_index=sample_index,
                parse_method=parse_method,
                llm_succeeded=llm_ok,
                truncated=member_truncated,
                format_retries=format_retries,
                stage1_base_rate=p0,
                probability=payload.probability,
                latency_seconds=round(time.perf_counter() - member_started, 4),
                usage=total_usage,
            )
        elif question.type == "multiple_choice":
            payload, parse_method = self._parse_multiple_choice(
                question, parsed_json, parse_source, reasoning, member_warnings
            )
            member_summary = EnsembleMemberSummary(
                model=model_name,
                sample_index=sample_index,
                parse_method=parse_method,
                llm_succeeded=llm_ok,
                truncated=member_truncated,
                format_retries=format_retries,
                stage1_base_rate=p0,
                probabilities=payload.probabilities,
                latency_seconds=round(time.perf_counter() - member_started, 4),
                usage=total_usage,
            )
        else:
            payload, parse_method = self._parse_continuous(
                question, parsed_json, parse_source, reasoning, member_warnings
            )
            member_summary = EnsembleMemberSummary(
                model=model_name,
                sample_index=sample_index,
                parse_method=parse_method,
                llm_succeeded=llm_ok,
                truncated=member_truncated,
                format_retries=format_retries,
                stage1_base_rate=p0,
                quantiles=payload.quantiles,
                latency_seconds=round(time.perf_counter() - member_started, 4),
                usage=total_usage,
            )

        return (
            payload,
            p0,
            criteria_checks,
            member_summary,
            total_retries,
            member_warnings,
            agent_executed,
            agent_calc_output,
        )

    def _aggregate_payloads(
        self,
        question: SanitizedQuestion,
        payloads: list[ForecastPayload],
        warnings: list[str],
    ) -> tuple[ForecastPayload, bool]:
        """Mean-ensemble multiple member payloads with optional cross-50% disagreement shrinkage."""
        if len(payloads) == 1:
            return payloads[0], False

        shrink_k = self._disagreement_shrinkage_k
        shrunk = False
        merged_reasoning = f"[Ensemble mean over {len(payloads)} members] " + payloads[0].reasoning

        if question.type == "binary":
            bin_preds = [p for p in payloads if isinstance(p, BinaryPrediction)]
            ps = [p.probability for p in bin_preds]
            mean_p = sum(ps) / len(ps)
            final_p = mean_p
            # Cross-50% disagreement shrinkage toward 0.5 when models straddle 0.5.
            if shrink_k is not None and min(ps) < 0.5 < max(ps):
                final_p = 0.5 + shrink_k * (mean_p - 0.5)
                shrunk = True
                warnings.append(
                    f"Cross-50% binary disagreement ({[round(x, 3) for x in ps]}); "
                    f"shrunk mean {mean_p:.4f} -> {final_p:.4f} (k={shrink_k})."
                )
            clamped = clamp_probability(final_p, self._config.prob_min, self._config.prob_max)
            return (
                BinaryPrediction(
                    probability=round(clamped, 6),
                    raw_probability=round(mean_p, 6),
                    reasoning=merged_reasoning,
                ),
                shrunk,
            )

        if question.type == "multiple_choice":
            mc_preds = [p for p in payloads if isinstance(p, MultipleChoicePrediction)]
            options = question.options or list(mc_preds[0].probabilities.keys())
            avg_raw = {
                opt: sum(p.probabilities.get(opt, 0.0) for p in mc_preds) / len(mc_preds)
                for opt in options
            }
            adjusted = dict(avg_raw)
            if shrink_k is not None:
                disputed_opts: list[str] = []
                for opt in options:
                    opt_ps = [p.probabilities.get(opt, 0.0) for p in mc_preds]
                    if min(opt_ps) < 0.5 < max(opt_ps):
                        adjusted[opt] = 0.5 + shrink_k * (avg_raw[opt] - 0.5)
                        disputed_opts.append(opt)
                if disputed_opts:
                    shrunk = True
                    warnings.append(
                        f"Cross-50% MC disagreement on {disputed_opts}; applied shrinkage k={shrink_k}."
                    )
            norm = normalize_multiple_choice_probs(
                adjusted,
                options=options,
                prob_min=self._config.prob_min,
                prob_max=self._config.prob_max,
            )
            return (
                MultipleChoicePrediction(
                    probabilities=norm,
                    raw_probabilities=avg_raw,
                    reasoning=merged_reasoning,
                ),
                shrunk,
            )

        # Numeric & Discrete: pointwise arithmetic mean of dynamic-length CDFs -> _standardize_cdf
        cont_preds = [
            p for p in payloads if isinstance(p, (NumericPrediction, DiscretePrediction))
        ]
        target_len = resolve_target_cdf_length(question)
        n_members = len(cont_preds)
        mean_cdf_raw = [
            sum(p.cdf[i] for p in cont_preds) / n_members for i in range(len(cont_preds[0].cdf))
        ]
        std_cdf = _standardize_cdf(
            mean_cdf_raw,
            open_lower_bound=question.open_lower_bound,
            open_upper_bound=question.open_upper_bound,
            target_len=target_len,
            warnings_out=warnings,
        )

        all_keys = sorted(
            {k for p in cont_preds for k in p.quantiles.keys()},
            key=lambda s: float(s),
        )
        mean_quantiles: dict[str, float] = {}
        for k in all_keys:
            vals = [p.quantiles[k] for p in cont_preds if k in p.quantiles]
            if vals:
                mean_quantiles[k] = round(sum(vals) / len(vals), 6)

        if question.type == "discrete":
            return (
                DiscretePrediction(
                    quantiles=mean_quantiles,
                    cdf=std_cdf,
                    inbound_outcome_count=question.inbound_outcome_count,
                    reasoning=merged_reasoning,
                ),
                False,
            )
        return (
            NumericPrediction(
                quantiles=mean_quantiles,
                cdf=std_cdf,
                reasoning=merged_reasoning,
            ),
            False,
        )

    async def aforecast_with_evidence(
        self,
        question: SanitizedQuestion,
        bundle: EvidenceBundle,
        *,
        evidence_bundle_path: Optional[str] = None,
    ) -> PredictionRecord:
        if not isinstance(question, SanitizedQuestion):
            raise TypeError(
                "TwoStageForecaster only accepts SanitizedQuestion; call sanitize_question() first."
            )
        assert_no_forbidden_fields(question)
        assert_no_forbidden_fields(bundle.model_dump())

        started = time.perf_counter()
        deadline = started + self._question_timeout_seconds
        payloads: list[ForecastPayload] = []
        p0_list: list[BaseRateEstimate] = []
        all_checks: list[str] = []
        members: list[EnsembleMemberSummary] = []
        total_usage = TokenUsage()
        total_retries = 0
        total_format_retries = 0
        any_truncated = False
        any_agent_py = False
        last_agent_out: Optional[str] = None
        all_warnings: list[str] = []

        budget_exhausted = False
        for model_name in self._models:
            if budget_exhausted:
                break
            for sample_idx in range(self._samples_per_model):
                if payloads and (deadline - time.perf_counter() <= 0.0):
                    all_warnings.append(
                        f"Question total timeout budget ({self._question_timeout_seconds:.1f}s) exceeded; "
                        f"stopped after {len(payloads)} completed ensemble member(s)."
                    )
                    budget_exhausted = True
                    break
                (
                    payload,
                    p0,
                    checks,
                    member_sum,
                    retries,
                    warns,
                    agent_ok,
                    agent_out,
                ) = await self._run_single_member(
                    question,
                    bundle,
                    model_name=model_name,
                    sample_index=sample_idx,
                    deadline=deadline,
                )
                payloads.append(payload)
                p0_list.append(p0)
                for chk in checks:
                    if chk not in all_checks:
                        all_checks.append(chk)
                members.append(member_sum)
                total_usage = _add_usage(total_usage, member_sum.usage)
                total_retries += retries
                total_format_retries += member_sum.format_retries
                if member_sum.truncated:
                    any_truncated = True
                if agent_ok:
                    any_agent_py = True
                if agent_out:
                    last_agent_out = agent_out
                all_warnings.extend(warns)

        final_payload, shrunk = self._aggregate_payloads(question, payloads, all_warnings)

        # Auto-humility shrinkage when verified live external evidence is absent
        # (binary & multiple_choice only: 0.75 * raw_p + 0.25 * uniform_p, then clamp & normalize).
        humility_shrunk = False
        if not bundle.has_verified_live_evidence:
            final_payload, humility_shrunk = apply_no_evidence_humility_shrinkage(
                question,
                final_payload,
                prob_min=self._config.prob_min,
                prob_max=self._config.prob_max,
                warnings=all_warnings,
            )

        any_llm_ok = any(m.llm_succeeded for m in members)
        parse_methods = [m.parse_method for m in members]
        if all(pm == "json" for pm in parse_methods):
            agg_parse = "json"
        elif any(pm == "json" for pm in parse_methods):
            agg_parse = "ensemble_mixed"
        elif any(pm == "regex_fallback" for pm in parse_methods):
            agg_parse = "regex_fallback"
        else:
            agg_parse = "prior_fallback"

        model_label = self._models[0] if len(self._models) == 1 else "+".join(self._models)

        return PredictionRecord(
            post_id=question.post_id,
            question_id=question.question_id,
            title=question.title,
            question_type=question.type,
            prediction=final_payload,
            model=model_label,
            latency_seconds=round(time.perf_counter() - started, 4),
            usage=total_usage,
            retries=total_retries,
            llm_succeeded=any_llm_ok,
            parse_method=agg_parse,
            warnings=all_warnings,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            stage1_base_rate=p0_list[0] if p0_list else None,
            criteria_checks=all_checks[:6],
            evidence_bundle_path=evidence_bundle_path,
            ensemble_members=members,
            truncated=any_truncated,
            format_retries=total_format_retries,
            disagreement_shrunk=shrunk,
            humility_shrunk=humility_shrunk,
            has_verified_live_evidence=bundle.has_verified_live_evidence,
            agent_python_executed=any_agent_py,
            agent_calc_output=last_agent_out,
            experiment_name=self._experiment_name,
        )

    async def aforecast_batch_with_evidence(
        self,
        items: Sequence[tuple[SanitizedQuestion, EvidenceBundle, Optional[str]]],
        *,
        max_concurrency: Optional[int] = None,
    ) -> list[PredictionRecord]:
        """Batch-forecast (question, evidence_bundle, bundle_path) tuples with asyncio.Semaphore."""
        limit = max(
            1,
            int(
                max_concurrency
                if max_concurrency is not None
                else (self._config.max_concurrency or DEFAULT_BATCH_CONCURRENCY)
            ),
        )
        sem = asyncio.Semaphore(limit)

        async def _run_one(
            idx: int,
            q: SanitizedQuestion,
            bundle: EvidenceBundle,
            bundle_path: Optional[str],
        ) -> tuple[int, PredictionRecord]:
            async with sem:
                rec = await self.aforecast_with_evidence(
                    q,
                    bundle,
                    evidence_bundle_path=bundle_path,
                )
                return idx, rec

        results = await asyncio.gather(
            *[
                asyncio.create_task(_run_one(i, q, bundle, bpath))
                for i, (q, bundle, bpath) in enumerate(items)
            ]
        )
        results.sort(key=lambda item: item[0])
        return [rec for _, rec in results]

