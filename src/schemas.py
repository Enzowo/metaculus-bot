"""Pydantic schemas for sanitized questions, retrieval bundles, 4 prediction types, and run outputs."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

QuestionType = Literal["binary", "numeric", "discrete", "multiple_choice"]
RetrievalMode = Literal["backtest", "live"]
TimeCutoffStatus = Literal["verified_time_cutoff", "unverified_time_cutoff"]
RetrievalCategory = Literal[
    "question_embedded_context",
    "official_resolution_page",
    "historical_finance_macro",
    "general_news_search",
    "prediction_market_anchor",
]

DEFAULT_CDF_LENGTH = 201
CDF_LENGTH = DEFAULT_CDF_LENGTH
CDF_MAX_STEP = 0.20
MC_SUM_TOLERANCE = 1e-4


class ScalingSpec(BaseModel):
    """Numeric / discrete scaling metadata from Metaculus questions."""

    model_config = ConfigDict(extra="ignore")

    range_min: Optional[float] = None
    range_max: Optional[float] = None
    nominal_min: Optional[float] = None
    nominal_max: Optional[float] = None
    zero_point: Optional[float] = None
    open_lower_bound: bool = False
    open_upper_bound: bool = False
    inbound_outcome_count: Optional[int] = None
    continuous_range: Optional[list[float]] = None


class SanitizedQuestion(BaseModel):
    """Leak-free question input allowed inside the forecasting & retrieval pipelines.

    Uses `extra='forbid'` so ground-truth fields (`resolution`,
    `actual_resolve_time`, `bot_aggregate_reference`, `status`) can never
    enter the forecasting modules.
    """

    model_config = ConfigDict(extra="forbid")

    post_id: int
    question_id: int
    url: str = ""
    title: str
    type: QuestionType
    open_time: Optional[str] = None
    scheduled_close_time: Optional[str] = None
    description: str = ""
    resolution_criteria: str = ""
    fine_print: str = ""
    unit: str = ""
    options: Optional[list[str]] = None
    open_lower_bound: bool = False
    open_upper_bound: bool = False
    inbound_outcome_count: Optional[int] = None
    scaling: ScalingSpec = Field(default_factory=ScalingSpec)
    question_weight: float = 1.0


def _validate_non_empty_reasoning(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("reasoning must be non-empty")
    return cleaned


def _validate_cdf_list(cdf: list[float], *, expected_len: Optional[int] = None) -> list[float]:
    if len(cdf) < 2:
        raise ValueError(f"CDF must have at least 2 points, got {len(cdf)}")
    if expected_len is not None and len(cdf) != expected_len:
        raise ValueError(f"CDF must have length {expected_len}, got {len(cdf)}")
    for idx, val in enumerate(cdf):
        if not math.isfinite(val):
            raise ValueError(f"CDF contains non-finite value at index {idx}: {val}")
        if val < -1e-12 or val > 1.0 + 1e-12:
            raise ValueError(f"CDF value out of [0, 1] at index {idx}: {val}")
        if idx > 0:
            diff = val - cdf[idx - 1]
            if diff < -1e-12:
                raise ValueError(
                    f"CDF is not monotonically non-decreasing at index {idx}: "
                    f"{cdf[idx - 1]} -> {val}"
                )
            if diff > CDF_MAX_STEP + 1e-9:
                raise ValueError(
                    f"CDF adjacent increment exceeds {CDF_MAX_STEP} at index {idx}: {diff:.6f}"
                )
    return cdf


class BinaryPrediction(BaseModel):
    question_type: Literal["binary"] = "binary"
    probability: float = Field(..., ge=0.0, le=1.0)
    raw_probability: Optional[float] = None
    reasoning: str

    @field_validator("reasoning")
    @classmethod
    def _check_reasoning(cls, v: str) -> str:
        return _validate_non_empty_reasoning(v)


class MultipleChoicePrediction(BaseModel):
    question_type: Literal["multiple_choice"] = "multiple_choice"
    probabilities: dict[str, float]
    raw_probabilities: Optional[dict[str, float]] = None
    reasoning: str

    @field_validator("reasoning")
    @classmethod
    def _check_reasoning(cls, v: str) -> str:
        return _validate_non_empty_reasoning(v)

    @model_validator(mode="after")
    def _check_probabilities(self) -> "MultipleChoicePrediction":
        if not self.probabilities:
            raise ValueError("probabilities dict cannot be empty")
        total = 0.0
        for opt, p in self.probabilities.items():
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                raise ValueError(f"Invalid probability for option {opt!r}: {p}")
            total += p
        if abs(total - 1.0) >= MC_SUM_TOLERANCE:
            raise ValueError(
                f"Multiple-choice probabilities must sum to 1 within {MC_SUM_TOLERANCE}, got {total:.8f}"
            )
        return self


class NumericPrediction(BaseModel):
    question_type: Literal["numeric"] = "numeric"
    quantiles: dict[str, float]
    cdf: list[float]
    reasoning: str

    @field_validator("reasoning")
    @classmethod
    def _check_reasoning(cls, v: str) -> str:
        return _validate_non_empty_reasoning(v)

    @field_validator("cdf")
    @classmethod
    def _check_cdf(cls, v: list[float]) -> list[float]:
        return _validate_cdf_list(v)


class DiscretePrediction(BaseModel):
    question_type: Literal["discrete"] = "discrete"
    quantiles: dict[str, float]
    cdf: list[float]
    inbound_outcome_count: Optional[int] = None
    reasoning: str

    @field_validator("reasoning")
    @classmethod
    def _check_reasoning(cls, v: str) -> str:
        return _validate_non_empty_reasoning(v)

    @field_validator("cdf")
    @classmethod
    def _check_cdf(cls, v: list[float]) -> list[float]:
        return _validate_cdf_list(v)


ForecastPayload = Annotated[
    Union[BinaryPrediction, MultipleChoicePrediction, NumericPrediction, DiscretePrediction],
    Field(discriminator="question_type"),
]


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


# ---------------------------------------------------------------------------
# Stage 2 Retrieval & Evidence Bundle Schemas
# ---------------------------------------------------------------------------


class EvidenceItem(BaseModel):
    """Single retrieved fact/document strictly timestamp-checked against scheduled_close_time."""

    source_name: str
    category: RetrievalCategory
    title: str
    url: str = ""
    published_at: Optional[str] = None
    cutoff_verified: bool = True
    time_cutoff_status: TimeCutoffStatus = "verified_time_cutoff"
    snippet: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceStatus(BaseModel):
    """Audit trail for every retrieval router slot on a question."""

    source_name: str
    category: RetrievalCategory
    time_cutoff_status: TimeCutoffStatus
    status: str
    item_count: int = 0
    note: str = ""


class StructuredFactSummary(BaseModel):
    """Cheap-model compressed structured summary of verified pre-cutoff evidence."""

    domain: str
    official_resolution_urls: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    baseline_metrics: list[str] = Field(default_factory=list)
    key_dates_and_deadlines: list[str] = Field(default_factory=list)
    resolution_edge_cases: list[str] = Field(default_factory=list)
    information_gaps: list[str] = Field(default_factory=list)
    compressed_summary: str


class EvidenceBundle(BaseModel):
    """Cached, strictly leak-free evidence package saved to cache/evidence_bundles/<post_id>.json."""

    post_id: int
    question_id: int
    title: str
    question_type: QuestionType
    open_time: Optional[str] = None
    scheduled_close_time: Optional[str] = None
    strict_no_leakage: bool = True
    retrieval_mode: RetrievalMode = "backtest"
    has_verified_live_evidence: bool = False
    domain: str
    official_resolution_urls: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    source_statuses: list[SourceStatus] = Field(default_factory=list)
    items: list[EvidenceItem] = Field(default_factory=list)
    summary: StructuredFactSummary
    created_at_utc: str
    compression_usage: TokenUsage = Field(default_factory=TokenUsage)
    compression_latency_seconds: float = 0.0
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 2 Two-Stage Reasoning & Ensemble Metadata
# ---------------------------------------------------------------------------


class BaseRateEstimate(BaseModel):
    """Stage 2A blind base-rate estimate P0 (computed without looking at evidence bundle)."""

    question_type: QuestionType
    reference_class: str = ""
    probability: Optional[float] = None
    probabilities: Optional[dict[str, float]] = None
    quantiles: Optional[dict[str, float]] = None
    reasoning: str = ""
    parse_method: str = "json"


class EnsembleMemberSummary(BaseModel):
    """Per-member trace for multi-sample / multi-model mean aggregation."""

    model: str
    sample_index: int
    parse_method: str
    llm_succeeded: bool = True
    truncated: bool = False
    format_retries: int = 0
    stage1_base_rate: Optional[BaseRateEstimate] = None
    probability: Optional[float] = None
    probabilities: Optional[dict[str, float]] = None
    quantiles: Optional[dict[str, float]] = None
    latency_seconds: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)


class PredictionRecord(BaseModel):
    """Single question output persisted as one line in predictions.jsonl."""

    post_id: int
    question_id: int
    title: str
    question_type: QuestionType
    prediction: ForecastPayload
    model: str
    latency_seconds: float
    usage: TokenUsage = Field(default_factory=TokenUsage)
    retries: int = 0
    llm_succeeded: bool = True
    parse_method: str = "json"
    warnings: list[str] = Field(default_factory=list)
    timestamp_utc: str

    # Optional Stage 2 & Stage 3 metadata (kept optional for backward compatibility)
    stage1_base_rate: Optional[BaseRateEstimate] = None
    criteria_checks: list[str] = Field(default_factory=list)
    evidence_bundle_path: Optional[str] = None
    ensemble_members: list[EnsembleMemberSummary] = Field(default_factory=list)
    truncated: bool = False
    format_retries: int = 0
    disagreement_shrunk: bool = False
    humility_shrunk: bool = False
    has_verified_live_evidence: Optional[bool] = None
    agent_python_executed: bool = False
    agent_calc_output: Optional[str] = None
    experiment_name: Optional[str] = None


class Stage1Summary(BaseModel):
    """Run-level telemetry and acceptance checks persisted to summary.json."""

    dataset_path: str
    model: str
    mock_mode: bool = False
    experiment_name: Optional[str] = None
    evidence_lock_sha256: Optional[str] = None
    total_questions: int
    succeeded: int
    failed: int
    llm_failed: int = 0
    truncation_count: int = 0
    format_retry_count: int = 0
    by_type_counts: dict[str, int]
    cdf_checked: int
    cdf_passed: int
    multiple_choice_checked: int
    multiple_choice_max_sum_error: float
    total_elapsed_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_retries: int
    total_warnings: int
    all_acceptance_criteria_passed: bool
    errors: list[str] = Field(default_factory=list)
