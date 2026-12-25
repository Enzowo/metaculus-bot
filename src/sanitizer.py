"""Strict anti-leakage sanitizer for benchmark questions.

Strips ground-truth and reference fields (`resolution`, `actual_resolve_time`,
`bot_aggregate_reference`, and `status`) before any data enters the forecasting
pipeline.
"""

from __future__ import annotations

from typing import Any

from src.schemas import SanitizedQuestion

FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "resolution",
        "actual_resolve_time",
        "bot_aggregate_reference",
    }
)

# Also strip dataset status ("resolved") to avoid leaking evaluation state.
STRIPPED_FIELDS: frozenset[str] = FORBIDDEN_FIELDS | frozenset({"status"})

ALLOWED_QUESTION_FIELDS: frozenset[str] = frozenset(SanitizedQuestion.model_fields.keys())


def _deep_strip_forbidden(obj: Any) -> Any:
    """Recursively remove forbidden keys from nested dicts/lists."""
    if isinstance(obj, dict):
        return {
            k: _deep_strip_forbidden(v)
            for k, v in obj.items()
            if k not in STRIPPED_FIELDS
        }
    if isinstance(obj, list):
        return [_deep_strip_forbidden(item) for item in obj]
    return obj


def assert_no_forbidden_fields(obj: Any, path: str = "$") -> None:
    """Raise ValueError if any forbidden field appears anywhere in `obj`."""
    if isinstance(obj, SanitizedQuestion):
        assert_no_forbidden_fields(obj.model_dump(), path=path)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_FIELDS:
                raise ValueError(f"Leakage detected: forbidden field {k!r} at {path}.{k}")
            assert_no_forbidden_fields(v, path=f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_forbidden_fields(item, path=f"{path}[{idx}]")


def sanitize_question(raw_question: dict[str, Any]) -> SanitizedQuestion:
    """Strip forbidden/ground-truth fields and return a validated SanitizedQuestion."""
    if not isinstance(raw_question, dict):
        raise TypeError(f"Expected raw question dict, got {type(raw_question).__name__}")

    cleaned = {
        k: _deep_strip_forbidden(v)
        for k, v in raw_question.items()
        if k in ALLOWED_QUESTION_FIELDS and k not in STRIPPED_FIELDS
    }

    # Ensure scaling dict exists cleanly even if None in raw JSON.
    if cleaned.get("scaling") is None:
        cleaned["scaling"] = {}

    sanitized = SanitizedQuestion.model_validate(cleaned)
    assert_no_forbidden_fields(sanitized)
    return sanitized


def sanitize_dataset(raw_questions: list[dict[str, Any]]) -> list[SanitizedQuestion]:
    """Sanitize a list of raw benchmark question dicts."""
    return [sanitize_question(q) for q in raw_questions]
