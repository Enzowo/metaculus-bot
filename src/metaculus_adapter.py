"""Metaculus API adapter shell for Stage 2+ live tournament integration.

In Stage 1, `dry_run=True` is enforced by default so no formal Metaculus
submissions or comments are sent.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from src.cdf import resample_cdf_for_metaculus, resolve_target_cdf_length, validate_cdf
from src.sanitizer import sanitize_question
from src.schemas import (
    BinaryPrediction,
    DiscretePrediction,
    ForecastPayload,
    MC_SUM_TOLERANCE,
    MultipleChoicePrediction,
    NumericPrediction,
    PredictionRecord,
    SanitizedQuestion,
)

logger = logging.getLogger(__name__)


@dataclass
class SubmissionReceipt:
    """Result of a Metaculus forecast + private comment submission (or dry-run)."""

    question_id: int
    dry_run: bool
    submitted: bool
    skipped_duplicate: bool = False
    is_private_comment: bool = True
    forecast_submitted: bool = False
    comment_submitted: bool = False
    forecast_payload: dict[str, Any] = field(default_factory=dict)
    comment_payload: dict[str, Any] = field(default_factory=dict)
    message: str = ""


class MetaculusAdapter:
    """API adapter for fetching questions, admin clarifications, duplicate checks, and submissions.

    Defaults to `dry_run=True`. Never transmits formal submissions unless
    `dry_run=False` is explicitly configured with a valid `METACULUS_TOKEN`.
    """

    def __init__(
        self,
        *,
        api_base: str = "https://www.metaculus.com/api",
        token: str = "",
        dry_run: bool = True,
        timeout_seconds: float = 30.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.token = token.strip()
        self.dry_run = dry_run
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client
        self._current_user_id: Optional[int] = None

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        if self._http_client is not None:
            return self._http_client.request(method, url, **kwargs)
        with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
            return client.request(method, url, **kwargs)

    def get_current_user_id(self) -> Optional[int]:
        """Return authenticated bot user ID via `/users/me/` (cached)."""
        if self.dry_run or not self.token:
            return None
        if self._current_user_id is not None:
            return self._current_user_id
        try:
            resp = self._request("GET", f"{self.api_base}/users/me/", headers=self._auth_headers())
            if resp.status_code == 200:
                uid = (resp.json() or {}).get("id")
                if uid is not None:
                    self._current_user_id = int(uid)
                    return self._current_user_id
        except Exception as exc:
            logger.debug("Could not resolve current user ID: %s", exc)
        return None

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Token {self.token}"
        return headers

    def _require_live_token(self) -> None:
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN is required when dry_run=False.")

    # ------------------------------------------------------------------
    # 1. Fetch questions
    # ------------------------------------------------------------------
    def fetch_question(self, post_id: int) -> dict[str, Any]:
        """Fetch a single Metaculus post/question definition by post_id."""
        url = f"{self.api_base}/posts/{post_id}/"
        if self.dry_run:
            logger.info("[DRY-RUN] Would GET %s", url)
            return {"dry_run": True, "url": url, "post_id": post_id}

        self._require_live_token()
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(url, headers=self._auth_headers())
            resp.raise_for_status()
            return resp.json()

    def fetch_tournament_questions(
        self,
        tournament_slug: str,
        *,
        status: str = "open",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch open questions for a Metaculus tournament slug."""
        url = f"{self.api_base}/posts/"
        params = {
            "tournaments": tournament_slug,
            "statuses": status,
            "limit": limit,
        }
        if self.dry_run:
            logger.info("[DRY-RUN] Would GET %s params=%s", url, params)
            return []

        self._require_live_token()
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(url, headers=self._auth_headers(), params=params)
            resp.raise_for_status()
            data = resp.json()
            return list(data.get("results", []))

    # ------------------------------------------------------------------
    # 2. Fetch admin / moderator clarification comments
    # ------------------------------------------------------------------
    def fetch_admin_comments(self, post_id: int) -> list[dict[str, Any]]:
        """Fetch admin/staff clarification comments for a Metaculus post."""
        url = f"{self.api_base}/comments/"
        params = {
            "post": post_id,
            "is_private": "false",
            "author_is_staff": "true",
            "limit": 100,
        }
        if self.dry_run:
            logger.info("[DRY-RUN] Would GET admin comments from %s params=%s", url, params)
            return []

        self._require_live_token()
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(url, headers=self._auth_headers(), params=params)
            resp.raise_for_status()
            comments = resp.json().get("results", [])

        # Filter for Metaculus staff / admin / curator clarifications.
        return [
            c
            for c in comments
            if (c.get("author") or {}).get("is_staff")
            or (c.get("author") or {}).get("is_superuser")
            or c.get("author_staff_permission") in ("admin", "curator")
        ]

    # ------------------------------------------------------------------
    # 3. Pre-submission duplicate & server-state checks
    # ------------------------------------------------------------------
    def has_existing_forecast(self, post_id: int, question_id: int) -> bool:
        """Check whether the current bot account already has an active forecast on this question."""
        url = f"{self.api_base}/posts/{post_id}/"
        if self.dry_run and not self.token:
            logger.info(
                "[DRY-RUN] Duplicate check for post_id=%d question_id=%d -> False",
                post_id,
                question_id,
            )
            return False

        self._require_live_token()
        resp = self._request("GET", url, headers=self._auth_headers())
        resp.raise_for_status()
        post = resp.json()

        q = post.get("question") or {}
        if q.get("id") == question_id or not q.get("id"):
            my_forecasts = q.get("my_forecasts") or {}
            latest = my_forecasts.get("latest")
            if isinstance(latest, dict):
                return latest.get("end_time") is None
            return bool(latest)
        return False

    def has_existing_private_comment(self, post_id: int) -> bool:
        """Check whether the current bot account already posted a private comment on this post."""
        if self.dry_run and not self.token:
            return False
        self._require_live_token()
        url = f"{self.api_base}/comments/"
        my_uid = self.get_current_user_id()
        params: dict[str, Any] = {"post": post_id, "is_private": "true", "limit": 50}
        if my_uid is not None:
            params["author"] = my_uid
        try:
            resp = self._request("GET", url, headers=self._auth_headers(), params=params)
            if resp.status_code != 200:
                return False
            results = (resp.json() or {}).get("results") or []
            if not results:
                return False
            for c in results:
                if not isinstance(c, dict):
                    continue
                if c.get("is_private") is False:
                    continue
                author_id = (c.get("author") or {}).get("id")
                if my_uid is None or author_id is None or int(author_id) == my_uid:
                    return True
            return False
        except Exception as exc:
            logger.warning("Private comment state check failed for post_id=%d: %s", post_id, exc)
            return False

    # ------------------------------------------------------------------
    # 4. Payload builder & submission with private comment (is_private=True)
    # ------------------------------------------------------------------
    def build_forecast_payload(
        self,
        question_id: int,
        prediction: ForecastPayload,
        *,
        open_lower_bound: bool = True,
        open_upper_bound: bool = True,
        question: Optional[SanitizedQuestion] = None,
    ) -> dict[str, Any]:
        """Build and strongly validate Metaculus v2 `/questions/forecast/` payload."""
        if isinstance(prediction, BinaryPrediction):
            return {
                "question": question_id,
                "probability_yes": prediction.probability,
            }
        if isinstance(prediction, MultipleChoicePrediction):
            return {
                "question": question_id,
                "probability_yes_per_category": prediction.probabilities,
            }
        if isinstance(prediction, (DiscretePrediction, NumericPrediction)):
            if question is not None:
                expected_len = resolve_target_cdf_length(question)
                open_lo = question.open_lower_bound
                open_hi = question.open_upper_bound
                cdf = list(prediction.cdf)
            elif isinstance(prediction, DiscretePrediction):
                expected_len = (
                    (prediction.inbound_outcome_count + 1)
                    if prediction.inbound_outcome_count
                    else len(prediction.cdf)
                )
                open_lo = open_lower_bound
                open_hi = open_upper_bound
                cdf = (
                    list(prediction.cdf)
                    if len(prediction.cdf) == expected_len
                    else resample_cdf_for_metaculus(
                        prediction.cdf,
                        inbound_outcome_count=prediction.inbound_outcome_count,
                        open_lower_bound=open_lo,
                        open_upper_bound=open_hi,
                    )
                )
            else:
                expected_len = len(prediction.cdf)
                open_lo = open_lower_bound
                open_hi = open_upper_bound
                cdf = list(prediction.cdf)

            ok_cdf, cdf_errs = validate_cdf(
                cdf,
                open_lower_bound=open_lo,
                open_upper_bound=open_hi,
                expected_len=expected_len,
                max_step=0.20,
            )
            if not ok_cdf:
                raise ValueError(
                    f"Pre-submission CDF validation failed for question_id={question_id}: "
                    f"{'; '.join(cdf_errs)}"
                )
            return {
                "question": question_id,
                "continuous_cdf": cdf,
            }
        raise TypeError(f"Unsupported prediction payload: {type(prediction).__name__}")

    def build_comment_payload(
        self,
        post_id: int,
        comment_text: str,
        *,
        is_private: bool = True,
    ) -> dict[str, Any]:
        """Build Metaculus comment payload with `is_private=True` by default."""
        return {
            "on_post": post_id,
            "text": comment_text.strip(),
            "is_private": bool(is_private),
            "included_forecast": True,
        }

    def _post_with_state_check(
        self,
        *,
        url: str,
        json_body: Any,
        check_already_done: Callable[[], bool],
        step_name: str,
        max_retries: int,
        retry_delay_seconds: float,
    ) -> bool:
        """POST to Metaculus; on transient disconnect/5xx, verify server state before retrying."""
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            if attempt > 0:
                if check_already_done():
                    logger.info(
                        "Server state confirms %s already persisted before retry %d; avoiding duplicate.",
                        step_name,
                        attempt,
                    )
                    return True
                time.sleep(retry_delay_seconds * attempt)
            try:
                resp = self._request("POST", url, headers=self._auth_headers(), json=json_body)
                if resp.status_code in (408, 429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Retryable HTTP {resp.status_code}: {resp.text[:300]}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return True
            except (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                is_retryable = isinstance(exc, (httpx.TransportError, httpx.TimeoutException)) or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in (408, 429, 500, 502, 503, 504)
                )
                last_exc = exc
                if not is_retryable or attempt >= max_retries:
                    # Final state check in case the last disconnect actually committed on server.
                    if is_retryable and check_already_done():
                        logger.info(
                            "Server state confirms %s persisted despite disconnect error.",
                            step_name,
                        )
                        return True
                    raise
                logger.warning(
                    "Transient error during %s (attempt %d/%d): %s; checking server state before retry.",
                    step_name,
                    attempt + 1,
                    max_retries + 1,
                    exc,
                )
        if last_exc is not None:
            raise last_exc
        return False

    def submit_forecast(
        self,
        *,
        post_id: int,
        question_id: int,
        prediction: ForecastPayload,
        comment_text: Optional[str] = None,
        is_private: bool = True,
        skip_if_exists: bool = True,
        open_lower_bound: bool = True,
        open_upper_bound: bool = True,
        question: Optional[SanitizedQuestion] = None,
        max_retries: int = 2,
        retry_delay_seconds: float = 1.5,
    ) -> SubmissionReceipt:
        """Submit forecast and private rationale comment (dry-run by default).

        Enforces:
        1. Pre-submission CDF & payload validation (exact `len(continuous_range)` & step <= 0.20).
        2. Idempotent skip if the bot already forecasted this question.
        3. Two-step commit: POST forecast first, then POST private comment (`is_private=True`),
           checking server state before any disconnect retry to prevent duplicates or missing comments.
        """
        if not self.dry_run and skip_if_exists and self.has_existing_forecast(post_id, question_id):
            logger.info(
                "Skipping post_id=%d question_id=%d (existing forecast detected).",
                post_id,
                question_id,
            )
            return SubmissionReceipt(
                question_id=question_id,
                dry_run=self.dry_run,
                submitted=False,
                skipped_duplicate=True,
                is_private_comment=is_private,
                message="Skipped duplicate forecast.",
            )

        forecast_payload = self.build_forecast_payload(
            question_id=question_id,
            prediction=prediction,
            open_lower_bound=open_lower_bound,
            open_upper_bound=open_upper_bound,
            question=question,
        )
        final_comment = comment_text if comment_text is not None else prediction.reasoning
        comment_payload = self.build_comment_payload(
            post_id=post_id,
            comment_text=final_comment,
            is_private=is_private,
        )

        if question is not None:
            ok_sub, sub_errs = self.validate_submission_payload(
                question, forecast_payload, comment_payload
            )
            if not ok_sub:
                raise ValueError(
                    f"Pre-submission validation failed for post_id={post_id} qid={question_id}: "
                    f"{'; '.join(sub_errs)}"
                )

        if self.dry_run:
            logger.info(
                "[DRY-RUN] Would POST forecast for question_id=%d and comment (is_private=%s) on post_id=%d",
                question_id,
                is_private,
                post_id,
            )
            return SubmissionReceipt(
                question_id=question_id,
                dry_run=True,
                submitted=False,
                skipped_duplicate=False,
                is_private_comment=is_private,
                forecast_payload=forecast_payload,
                comment_payload=comment_payload,
                message="Dry-run only; no request sent to Metaculus.",
            )

        self._require_live_token()
        forecast_url = f"{self.api_base}/questions/forecast/"
        comment_url = f"{self.api_base}/comments/create/"

        # Step 1: POST forecast (check server state before any retry on disconnect).
        forecast_ok = self._post_with_state_check(
            url=forecast_url,
            json_body=[forecast_payload],
            check_already_done=lambda: self.has_existing_forecast(post_id, question_id),
            step_name=f"forecast(post_id={post_id}, qid={question_id})",
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
        )

        # Step 2: POST private comment (`is_private=True`), checking server state before retry.
        comment_ok = self._post_with_state_check(
            url=comment_url,
            json_body=comment_payload,
            check_already_done=lambda: self.has_existing_private_comment(post_id),
            step_name=f"private_comment(post_id={post_id})",
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
        )

        return SubmissionReceipt(
            question_id=question_id,
            dry_run=False,
            submitted=forecast_ok and comment_ok,
            skipped_duplicate=False,
            is_private_comment=is_private,
            forecast_submitted=forecast_ok,
            comment_submitted=comment_ok,
            forecast_payload=forecast_payload,
            comment_payload=comment_payload,
            message="Submitted forecast and private comment successfully.",
        )

    # ------------------------------------------------------------------
    # 5. Full dry-run end-to-end simulation: Pull -> Forecast -> Validate -> Payload
    # ------------------------------------------------------------------
    def validate_submission_payload(
        self,
        question: SanitizedQuestion,
        forecast_payload: dict[str, Any],
        comment_payload: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        """Validate Metaculus submission payload before transmission."""
        errors: list[str] = []
        if forecast_payload.get("question") != question.question_id:
            errors.append("question_id mismatch in forecast_payload")
        if comment_payload.get("is_private") is not True:
            errors.append("comment_payload.is_private must be True for tournament bot comments")
        if not str(comment_payload.get("text") or "").strip():
            errors.append("comment_payload.text must be non-empty")

        if question.type == "binary":
            p = forecast_payload.get("probability_yes")
            if not isinstance(p, (int, float)) or not (0.001 <= p <= 0.999):
                errors.append(f"Invalid binary probability_yes: {p}")
        elif question.type == "multiple_choice":
            probs = forecast_payload.get("probability_yes_per_category")
            if not isinstance(probs, dict) or not probs:
                errors.append("Missing probability_yes_per_category dict")
            else:
                if abs(sum(probs.values()) - 1.0) >= MC_SUM_TOLERANCE:
                    errors.append(f"MC probabilities sum error >= {MC_SUM_TOLERANCE}")
        else:
            cdf = forecast_payload.get("continuous_cdf")
            expected_len = resolve_target_cdf_length(question)
            if not isinstance(cdf, list):
                errors.append("Missing continuous_cdf list")
            else:
                ok_cdf, cdf_errs = validate_cdf(
                    cdf,
                    open_lower_bound=question.open_lower_bound,
                    open_upper_bound=question.open_upper_bound,
                    expected_len=expected_len,
                )
                if not ok_cdf:
                    errors.extend(cdf_errs)

        return len(errors) == 0, errors

    def simulate_dry_run_pipeline(
        self,
        raw_questions: list[dict[str, Any]],
        forecast_fn: Callable[[SanitizedQuestion], PredictionRecord],
        *,
        tournament_slug: str = "bot-testing-area",
        project_id: int = 32977,
    ) -> dict[str, Any]:
        """Simulate Pull -> Forecast -> Validate -> Submit Payload strictly in dry-run mode."""
        if not self.dry_run:
            raise RuntimeError("simulate_dry_run_pipeline requires dry_run=True.")

        # Step 1: Pull (simulated via dry-run API calls + provided question fixtures)
        _ = self.fetch_tournament_questions(tournament_slug)
        results: list[dict[str, Any]] = []
        all_valid = True

        for raw_q in raw_questions:
            post_id = int(raw_q["post_id"])
            _ = self.fetch_question(post_id)
            admin_comments = self.fetch_admin_comments(post_id)
            sanitized = sanitize_question(raw_q)

            # Step 2: Forecast
            rec = forecast_fn(sanitized)

            # Step 3 & 4: Duplicate check + Build Submission Payload (dry-run)
            receipt = self.submit_forecast(
                post_id=sanitized.post_id,
                question_id=sanitized.question_id,
                prediction=rec.prediction,
                is_private=True,
                skip_if_exists=True,
                open_lower_bound=sanitized.open_lower_bound,
                open_upper_bound=sanitized.open_upper_bound,
            )

            valid, errs = self.validate_submission_payload(
                sanitized,
                receipt.forecast_payload,
                receipt.comment_payload,
            )
            if not valid:
                all_valid = False

            results.append(
                {
                    "post_id": sanitized.post_id,
                    "question_id": sanitized.question_id,
                    "question_type": sanitized.type,
                    "admin_comments_fetched": len(admin_comments),
                    "dry_run": receipt.dry_run,
                    "submitted": receipt.submitted,
                    "skipped_duplicate": receipt.skipped_duplicate,
                    "is_private_comment": receipt.comment_payload.get("is_private"),
                    "payload_valid": valid,
                    "validation_errors": errs,
                    "forecast_payload_keys": sorted(receipt.forecast_payload.keys()),
                    "cdf_length": len(receipt.forecast_payload.get("continuous_cdf", []))
                    if "continuous_cdf" in receipt.forecast_payload
                    else None,
                }
            )

        return {
            "tournament_slug": tournament_slug,
            "project_id": project_id,
            "dry_run": True,
            "total_simulated": len(results),
            "all_payloads_valid": all_valid,
            "items": results,
        }


def _cli_main() -> int:
    from src.config import DEFAULT_DATASET_PATH, AppConfig
    from src.forecaster import MinimalForecaster
    from src.llm_client import MockLLMClient

    parser = argparse.ArgumentParser(
        description="Simulate full Metaculus dry-run pipeline (Pull -> Forecast -> Validate -> Submit Payload)."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--tournament-slug", default="bot-testing-area")
    parser.add_argument("--project-id", type=int, default=32977)
    parser.add_argument("--limit", type=int, default=4, help="Number of sample questions across all 4 types.")
    args = parser.parse_args()

    raw_all = json.loads(args.dataset.read_text(encoding="utf-8"))["questions"]
    # Pick one question of each type up to limit so all 4 types are exercised.
    picked: list[dict[str, Any]] = []
    seen_types: set[str] = set()
    for q in raw_all:
        if q["type"] not in seen_types:
            picked.append(q)
            seen_types.add(q["type"])
    if len(picked) < args.limit:
        for q in raw_all:
            if q not in picked and len(picked) < args.limit:
                picked.append(q)

    adapter = MetaculusAdapter(dry_run=True)
    forecaster = MinimalForecaster(MockLLMClient(), AppConfig(deepseek_api_key=""))
    report = adapter.simulate_dry_run_pipeline(
        picked[: args.limit],
        forecaster.forecast,
        tournament_slug=args.tournament_slug,
        project_id=args.project_id,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_payloads_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
