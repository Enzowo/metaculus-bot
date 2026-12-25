"""OpenAI-compatible sync/async LLM client with robust retry and fallback parsing."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import httpx

from src.config import AppConfig
from src.schemas import TokenUsage

logger = logging.getLogger(__name__)

RETRYABLE_HTTP_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
NON_RETRYABLE_ERROR_CODES = {400, 401, 403, 404, 422}
DEFAULT_LLM_HARD_TIMEOUT_SECONDS = 180.0


class LLMError(RuntimeError):
    """Base error raised by LLMClient."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after: Optional[float] = None,
        retries: int = 0,
    ):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after
        self.retries = retries


@dataclass
class LLMResponse:
    """Normalized chat completion response with telemetry."""

    content: str
    reasoning_content: str = ""
    model: str = ""
    finish_reason: str = "stop"
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_seconds: float = 0.0
    retries: int = 0
    raw_response: dict[str, Any] = field(default_factory=dict)


class LLMClientProtocol(Protocol):
    """Protocol implemented by both OpenAICompatibleLLMClient and MockLLMClient."""

    @property
    def model(self) -> str: ...

    async def acomplete(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse: ...

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse: ...


def _parse_retry_after(header_value: Optional[str]) -> Optional[float]:
    if not header_value:
        return None
    try:
        val = float(header_value.strip())
        return max(0.0, min(val, 60.0))
    except ValueError:
        return None


def _inspect_payload_for_wrapped_error(payload: Any) -> Optional[LLMError]:
    """Detect errors and rate-limit responses wrapped inside HTTP 200 JSON bodies."""
    if not isinstance(payload, dict):
        return LLMError(
            f"Unexpected non-object JSON payload: {type(payload).__name__}",
            retryable=True,
        )

    # Case 1: Standard OpenAI-style {"error": ...} inside HTTP 200
    if "error" in payload and payload["error"]:
        err = payload["error"]
        if isinstance(err, dict):
            msg = str(err.get("message") or err.get("msg") or err)
            code = err.get("code") or err.get("status")
            err_type = str(err.get("type") or "").lower()
        else:
            msg = str(err)
            code = None
            err_type = ""

        lower_msg = msg.lower()
        is_rate_limit = (
            code in (429, "429", "rate_limit_exceeded", "too_many_requests")
            or "rate limit" in lower_msg
            or "too many requests" in lower_msg
            or "quota" in lower_msg
            or "throttl" in lower_msg
            or "rate_limit" in err_type
        )
        is_server = (
            code in (500, 502, 503, 504, "500", "502", "503", "504", "overloaded", "server_error")
            or "overload" in lower_msg
            or "timeout" in lower_msg
            or "temporarily unavailable" in lower_msg
            or "busy" in lower_msg
        )
        is_auth = (
            code in NON_RETRYABLE_ERROR_CODES
            or "invalid api key" in lower_msg
            or "unauthorized" in lower_msg
            or "authentication" in lower_msg
        )
        retryable = (is_rate_limit or is_server) and not is_auth
        return LLMError(f"HTTP 200 wrapped error (code={code}): {msg}", retryable=retryable)

    # Case 2: Non-standard gateway envelope {"code": 429/500/..., "msg": "..."} without choices
    if "choices" not in payload:
        code = payload.get("code") or payload.get("status_code") or payload.get("status")
        msg = payload.get("msg") or payload.get("message") or str(payload)[:300]
        lower_msg = str(msg).lower()
        is_non_retryable = (
            code in NON_RETRYABLE_ERROR_CODES
            or "invalid api key" in lower_msg
            or "unauthorized" in lower_msg
        )
        return LLMError(
            f"HTTP 200 missing 'choices' (code={code}): {msg}",
            retryable=not is_non_retryable,
        )

    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) == 0:
        return LLMError("HTTP 200 returned empty 'choices' list", retryable=True)

    return None


def _extract_response_from_payload(
    payload: dict[str, Any],
    *,
    default_model: str,
    latency_seconds: float,
    retries: int,
) -> LLMResponse:
    wrapped_err = _inspect_payload_for_wrapped_error(payload)
    if wrapped_err is not None:
        raise wrapped_err

    choice = payload["choices"][0]
    message = choice.get("message") or {}
    content = (message.get("content") or "").strip()
    reasoning_content = (message.get("reasoning_content") or "").strip()
    finish_reason = str(choice.get("finish_reason") or "stop")

    if not content and not reasoning_content:
        raise LLMError("LLM returned empty message content", retryable=True)

    usage_raw = payload.get("usage") or {}
    prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
    completion_tokens = int(usage_raw.get("completion_tokens") or 0)
    total_tokens = int(usage_raw.get("total_tokens") or (prompt_tokens + completion_tokens))

    return LLMResponse(
        content=content or reasoning_content,
        reasoning_content=reasoning_content,
        model=str(payload.get("model") or default_model),
        finish_reason=finish_reason,
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        latency_seconds=latency_seconds,
        retries=retries,
        raw_response=payload,
    )


class OpenAICompatibleLLMClient:
    """Async & sync OpenAI-compatible chat completions client."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._endpoint = f"{config.deepseek_base_url}/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {config.deepseek_api_key}",
            "Content-Type": "application/json",
        }
        self._async_client: Optional[httpx.AsyncClient] = None
        self._sync_client: Optional[httpx.Client] = None

    @property
    def model(self) -> str:
        return self._config.deepseek_model

    def _build_body(
        self,
        messages: list[dict[str, str]],
        model: Optional[str],
        max_tokens: Optional[int],
        temperature: Optional[float],
    ) -> dict[str, Any]:
        return {
            "model": model or self._config.deepseek_model,
            "messages": messages,
            "max_tokens": max_tokens if max_tokens is not None else self._config.max_tokens,
            "temperature": temperature if temperature is not None else self._config.temperature,
        }

    def _compute_backoff(self, attempt: int, retry_after: Optional[float]) -> float:
        if retry_after is not None:
            return retry_after
        base = self._config.retry_base_delay * (2**attempt)
        jitter = random.uniform(0.0, 0.35 * max(self._config.retry_base_delay, 0.1))
        return min(base + jitter, 30.0)

    def _parse_http_response(
        self,
        resp: httpx.Response,
        *,
        elapsed: float,
        retries: int,
    ) -> LLMResponse:
        if resp.status_code != 200:
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            retryable = resp.status_code in RETRYABLE_HTTP_STATUS
            snippet = resp.text[:300]
            raise LLMError(
                f"HTTP {resp.status_code} from LLM endpoint: {snippet}",
                retryable=retryable,
                retry_after=retry_after,
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise LLMError(
                f"HTTP 200 contained invalid JSON: {resp.text[:200]}",
                retryable=True,
            ) from exc

        return _extract_response_from_payload(
            payload,
            default_model=self._config.deepseek_model,
            latency_seconds=elapsed,
            retries=retries,
        )

    async def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._config.timeout_seconds)
            )
        return self._async_client

    def _get_sync_client(self) -> httpx.Client:
        if self._sync_client is None or self._sync_client.is_closed:
            self._sync_client = httpx.Client(
                timeout=httpx.Timeout(self._config.timeout_seconds)
            )
        return self._sync_client

    async def aclose(self) -> None:
        if self._async_client is not None and not self._async_client.is_closed:
            await self._async_client.aclose()

    def close(self) -> None:
        if self._sync_client is not None and not self._sync_client.is_closed:
            self._sync_client.close()

    async def acomplete(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse:
        body = self._build_body(messages, model, max_tokens, temperature)
        client = await self._get_async_client()
        hard_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self._config.timeout_seconds or DEFAULT_LLM_HARD_TIMEOUT_SECONDS)
        )
        max_retries = self._config.max_retries
        start_total = time.perf_counter()
        deadline = start_total + hard_timeout

        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                err = LLMError(
                    f"LLM async hard timeout exceeded ({hard_timeout:.1f}s) before attempt {attempt + 1}",
                    retryable=False,
                    retries=attempt,
                )
                logger.error("%s", err)
                raise err

            req_timeout = httpx.Timeout(remaining)
            try:
                resp = await asyncio.wait_for(
                    client.post(
                        self._endpoint,
                        headers=self._headers,
                        json=body,
                        timeout=req_timeout,
                    ),
                    timeout=remaining,
                )
                elapsed = time.perf_counter() - start_total
                result = self._parse_http_response(resp, elapsed=elapsed, retries=attempt)
                logger.info(
                    "LLM async ok | model=%s finish=%s latency=%.2fs tokens=%d (p=%d c=%d) retries=%d",
                    result.model,
                    result.finish_reason,
                    result.latency_seconds,
                    result.usage.total_tokens,
                    result.usage.prompt_tokens,
                    result.usage.completion_tokens,
                    attempt,
                )
                return result
            except (asyncio.TimeoutError, TimeoutError, httpx.TimeoutException) as exc:
                elapsed = time.perf_counter() - start_total
                rem_after = deadline - time.perf_counter()
                # Do not retry if the hard timeout budget has been exhausted.
                can_retry = rem_after > 0.05 and elapsed < hard_timeout * 0.95
                last_err = LLMError(
                    f"Hard timeout/request timeout after {elapsed:.1f}s (limit={hard_timeout:.1f}s): {exc}",
                    retryable=can_retry,
                )
            except httpx.TransportError as exc:
                last_err = LLMError(f"Network/transport error: {exc}", retryable=True)
            except LLMError as exc:
                last_err = exc

            assert isinstance(last_err, LLMError)
            last_err.retries = attempt
            if not last_err.retryable or attempt >= max_retries:
                logger.error("LLM async failed after %d retries: %s", attempt, last_err)
                raise last_err

            rem_before_sleep = deadline - time.perf_counter()
            if rem_before_sleep <= 0.05:
                timeout_err = LLMError(
                    f"LLM async hard timeout exceeded ({hard_timeout:.1f}s) before retry {attempt + 1}: {last_err}",
                    retryable=False,
                    retries=attempt,
                )
                logger.error("%s", timeout_err)
                raise timeout_err

            delay = min(self._compute_backoff(attempt, last_err.retry_after), max(0.0, rem_before_sleep - 0.05))
            logger.warning(
                "LLM async retry %d/%d in %.2fs due to: %s",
                attempt + 1,
                max_retries,
                delay,
                last_err,
            )
            await asyncio.sleep(delay)

        raise last_err or LLMError("Unknown LLM failure")

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse:
        body = self._build_body(messages, model, max_tokens, temperature)
        client = self._get_sync_client()
        hard_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self._config.timeout_seconds or DEFAULT_LLM_HARD_TIMEOUT_SECONDS)
        )
        max_retries = self._config.max_retries
        start_total = time.perf_counter()
        deadline = start_total + hard_timeout

        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                err = LLMError(
                    f"LLM sync hard timeout exceeded ({hard_timeout:.1f}s) before attempt {attempt + 1}",
                    retryable=False,
                    retries=attempt,
                )
                logger.error("%s", err)
                raise err

            req_timeout = httpx.Timeout(remaining)
            try:
                resp = client.post(
                    self._endpoint,
                    headers=self._headers,
                    json=body,
                    timeout=req_timeout,
                )
                elapsed = time.perf_counter() - start_total
                result = self._parse_http_response(resp, elapsed=elapsed, retries=attempt)
                logger.info(
                    "LLM sync ok | model=%s finish=%s latency=%.2fs tokens=%d (p=%d c=%d) retries=%d",
                    result.model,
                    result.finish_reason,
                    result.latency_seconds,
                    result.usage.total_tokens,
                    result.usage.prompt_tokens,
                    result.usage.completion_tokens,
                    attempt,
                )
                return result
            except httpx.TimeoutException as exc:
                elapsed = time.perf_counter() - start_total
                rem_after = deadline - time.perf_counter()
                can_retry = rem_after > 0.05 and elapsed < hard_timeout * 0.95
                last_err = LLMError(
                    f"Hard timeout/request timeout after {elapsed:.1f}s (limit={hard_timeout:.1f}s): {exc}",
                    retryable=can_retry,
                )
            except httpx.TransportError as exc:
                last_err = LLMError(f"Network/transport error: {exc}", retryable=True)
            except LLMError as exc:
                last_err = exc

            assert isinstance(last_err, LLMError)
            last_err.retries = attempt
            if not last_err.retryable or attempt >= max_retries:
                logger.error("LLM sync failed after %d retries: %s", attempt, last_err)
                raise last_err

            rem_before_sleep = deadline - time.perf_counter()
            if rem_before_sleep <= 0.05:
                timeout_err = LLMError(
                    f"LLM sync hard timeout exceeded ({hard_timeout:.1f}s) before retry {attempt + 1}: {last_err}",
                    retryable=False,
                    retries=attempt,
                )
                logger.error("%s", timeout_err)
                raise timeout_err

            delay = min(self._compute_backoff(attempt, last_err.retry_after), max(0.0, rem_before_sleep - 0.05))
            logger.warning(
                "LLM sync retry %d/%d in %.2fs due to: %s",
                attempt + 1,
                max_retries,
                delay,
                last_err,
            )
            time.sleep(delay)

        raise last_err or LLMError("Unknown LLM failure")


# ---------------------------------------------------------------------------
# Fault-tolerant JSON & regex extraction utilities
# ---------------------------------------------------------------------------

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _try_loads_dict(candidate: str) -> Optional[dict[str, Any]]:
    cleaned = candidate.strip()
    if not cleaned:
        return None
    for text in (cleaned, _TRAILING_COMMA_RE.sub(r"\1", cleaned)):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract the best JSON dict from LLM text (direct, fenced, or balanced braces)."""
    if not text:
        return None

    direct = _try_loads_dict(text)
    if direct is not None:
        return direct

    # Prefer the last fenced JSON block (reasoning often appears before final answer).
    fenced = _FENCED_JSON_RE.findall(text)
    for block in reversed(fenced):
        parsed = _try_loads_dict(block)
        if parsed is not None:
            return parsed

    # Scan for balanced `{ ... }` blocks from right to left.
    candidates: list[str] = []
    depth = 0
    start_idx: Optional[int] = None
    in_string = False
    escape = False
    for idx, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    candidates.append(text[start_idx : idx + 1])
                    start_idx = None

    for block in reversed(candidates):
        parsed = _try_loads_dict(block)
        if parsed is not None:
            return parsed

    return None


def normalize_probability_value(raw: float) -> Optional[float]:
    """Convert raw numeric value (0..1 or 0..100 percentage) into [0, 1]."""
    if not math.isfinite(raw):
        return None
    if 0.0 <= raw <= 1.0:
        return raw
    if 1.0 < raw <= 100.0:
        return raw / 100.0
    return None


_PROB_KEY_RE = re.compile(
    r"(?:probability|prob|p_yes|likelihood|chance)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(%)?",
    re.IGNORECASE,
)
_PCT_RE = re.compile(r"\b([0-9]{1,3}(?:\.[0-9]+)?)\s*%")
_DEC_PROB_RE = re.compile(r"\b(0\.[0-9]+|1\.0+)\b")


def extract_probability_fallback(text: str) -> Optional[float]:
    """Regex fallback to extract a binary probability from free-form text."""
    if not text:
        return None

    key_matches = list(_PROB_KEY_RE.finditer(text))
    if key_matches:
        m = key_matches[-1]
        val = float(m.group(1))
        if m.group(2) == "%":
            return normalize_probability_value(val / 100.0 if val <= 1.0 else val)
        return normalize_probability_value(val)

    pct_matches = list(_PCT_RE.finditer(text))
    if pct_matches:
        val = float(pct_matches[-1].group(1))
        if 0.0 <= val <= 100.0:
            return val / 100.0

    dec_matches = list(_DEC_PROB_RE.finditer(text))
    if dec_matches:
        val = float(dec_matches[-1].group(1))
        return normalize_probability_value(val)

    return None


def extract_multiple_choice_fallback(
    text: str,
    options: list[str],
) -> Optional[dict[str, float]]:
    """Regex fallback to extract option probabilities from free-form text."""
    if not text or not options:
        return None

    found: dict[str, float] = {}
    for opt in options:
        escaped = re.escape(opt)
        pattern = re.compile(
            rf"{escaped}[\"'`]*\s*[:=\-–—]\s*([0-9]+(?:\.[0-9]+)?)\s*(%)?",
            re.IGNORECASE,
        )
        matches = list(pattern.finditer(text))
        if matches:
            m = matches[-1]
            val = float(m.group(1))
            if m.group(2) == "%":
                val = val / 100.0
            norm = normalize_probability_value(val)
            if norm is not None:
                found[opt] = norm

    return found if found else None


_QUANTILE_LINE_RE = re.compile(
    r"(?:p|q|percentile|quantile)?\s*\"?(0?\.\d+|[1-9]\d?)\s*(?:th|st|nd|rd)?\s*(?:percentile|%|quantile)?\"?\s*[:=\-]\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)


def extract_quantiles_fallback(text: str) -> Optional[dict[float, float]]:
    """Regex fallback to extract {percentile: value} pairs from free-form text."""
    if not text:
        return None
    out: dict[float, float] = {}
    for m in _QUANTILE_LINE_RE.finditer(text):
        raw_p = float(m.group(1))
        raw_v = float(m.group(2).replace(",", ""))
        p = raw_p / 100.0 if raw_p > 1.0 else raw_p
        if 0.0 < p < 1.0 and math.isfinite(raw_v):
            out[round(p, 4)] = raw_v
    return out if len(out) >= 2 else None


class MockLLMClient:
    """Deterministic offline LLM client for local architecture smoke testing."""

    def __init__(self, model: str = "mock-deepseek-flash") -> None:
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def _synthesize(self, messages: list[dict[str, str]], model: Optional[str] = None) -> LLMResponse:
        prompt = "\n".join(m.get("content", "") for m in messages)
        prompt_tokens = max(50, len(prompt) // 4)
        used_model = model or self._model

        if "AGENT_MODE: python_verification" in prompt:
            py_text = (
                "```python\n"
                "p0 = 0.35\n"
                "odds = p0 / (1 - p0)\n"
                "updated = (odds * 1.2) / (1 + odds * 1.2)\n"
                "print(f'sanity_check_updated={updated:.4f}')\n"
                "```"
            )
            return LLMResponse(
                content=py_text,
                model=used_model,
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=45, total_tokens=prompt_tokens + 45),
                latency_seconds=0.004,
                retries=0,
            )

        if "TASK_MODE: retrieval_plan_and_compress" in prompt:
            body: dict[str, Any] = {
                "domain": "macroeconomics" if "jobs" in prompt.lower() else "geopolitics",
                "official_resolution_urls": re.findall(r"https?://[^\s\)\]>\"']+", prompt)[:3],
                "search_queries": ["pre-cutoff baseline data", "official status update"],
                "key_facts": [
                    "Extracted verified pre-cutoff context directly from the question text.",
                    "Unverified external live sources were disabled to prevent future leakage.",
                ],
                "baseline_metrics": ["Historical baseline noted in question description."],
                "key_dates_and_deadlines": ["Check resolution deadline and timezone carefully."],
                "resolution_edge_cases": ["Verify open/closed bounds and exact official source criteria."],
                "information_gaps": ["Live post-open updates unavailable under strict historical cutoff."],
                "compressed_summary": "Verified pre-cutoff summary synthesized strictly from time-safe sources.",
            }
        elif "STAGE_MODE: blind_base_rate" in prompt:
            if "QUESTION_TYPE: binary" in prompt:
                body = {
                    "reference_class": "Comparable short-horizon institutional/event base rate",
                    "reasoning": "Blind base-rate estimate prior to reviewing evidence bundle.",
                    "probability": 0.35,
                }
            elif "QUESTION_TYPE: multiple_choice" in prompt:
                opts_match = re.search(r"OPTIONS_JSON:\s*(\[.*?\])", prompt, re.DOTALL)
                options = json.loads(opts_match.group(1)) if opts_match else ["Option A", "Option B"]
                probs = {opt: round(1.0 / len(options), 6) for opt in options}
                body = {
                    "reference_class": "Uniform / weakly informative categorical prior",
                    "reasoning": "Blind categorical prior across listed options.",
                    "probabilities": probs,
                }
            else:
                r_match = re.search(
                    r"RANGE_BOUNDS:\s*min=([-+]?[0-9.eE+-]+)\s*max=([-+]?[0-9.eE+-]+)",
                    prompt,
                )
                r_min = float(r_match.group(1)) if r_match else 0.0
                r_max = float(r_match.group(2)) if r_match else 100.0
                span = r_max - r_min
                body = {
                    "reference_class": "Wide historical range prior",
                    "reasoning": "Blind base-rate quantile prior centered in the nominal range.",
                    "quantiles": {
                        "0.1": round(r_min + 0.12 * span, 6),
                        "0.2": round(r_min + 0.22 * span, 6),
                        "0.4": round(r_min + 0.40 * span, 6),
                        "0.5": round(r_min + 0.50 * span, 6),
                        "0.6": round(r_min + 0.60 * span, 6),
                        "0.8": round(r_min + 0.78 * span, 6),
                        "0.9": round(r_min + 0.88 * span, 6),
                    },
                }
        elif "QUESTION_TYPE: binary" in prompt:
            body = {
                "reasoning": "Offline mock estimate based on P0 and verified evidence bundle.",
                "criteria_checks": ["Verified deadline timezone", "Verified official resolution source"],
                "probability": 0.42,
            }
        elif "QUESTION_TYPE: multiple_choice" in prompt:
            opts_match = re.search(r"OPTIONS_JSON:\s*(\[.*?\])", prompt, re.DOTALL)
            options = json.loads(opts_match.group(1)) if opts_match else ["Option A", "Option B"]
            weights = [float(i + 1) for i in range(len(options))]
            total = sum(weights)
            probs = {opt: round(w / total, 6) for opt, w in zip(options, weights)}
            body = {
                "reasoning": "Offline mock distribution across listed options based on P0 and evidence.",
                "criteria_checks": ["Verified exact option wording and mutual exclusivity"],
                "probabilities": probs,
            }
        else:
            r_match = re.search(
                r"RANGE_BOUNDS:\s*min=([-+]?[0-9.eE+-]+)\s*max=([-+]?[0-9.eE+-]+)",
                prompt,
            )
            r_min = float(r_match.group(1)) if r_match else 0.0
            r_max = float(r_match.group(2)) if r_match else 100.0
            span = r_max - r_min
            qs = {
                "0.1": round(r_min + 0.15 * span, 6),
                "0.2": round(r_min + 0.25 * span, 6),
                "0.4": round(r_min + 0.42 * span, 6),
                "0.5": round(r_min + 0.50 * span, 6),
                "0.6": round(r_min + 0.58 * span, 6),
                "0.8": round(r_min + 0.75 * span, 6),
                "0.9": round(r_min + 0.85 * span, 6),
            }
            body = {
                "reasoning": "Offline mock quantile forecast centered inside the question scaling range.",
                "criteria_checks": ["Verified raw unit scale", "Verified open/closed boundary tails"],
                "quantiles": qs,
            }

        content = json.dumps(body, ensure_ascii=False)
        completion_tokens = max(30, len(content) // 4)
        return LLMResponse(
            content=content,
            model=used_model,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            latency_seconds=0.005,
            retries=0,
        )

    async def acomplete(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse:
        return self._synthesize(messages, model=model)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse:
        return self._synthesize(messages, model=model)
