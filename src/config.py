"""Configuration loader for Metaculus FutureEval Stage 1 & Stage 2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "futureeval_summer2026_20q.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs" / "stage1_smoke"
DEFAULT_STAGE2_OUTPUT_DIR = PROJECT_ROOT / "runs" / "stage2_eval"
DEFAULT_STAGE3_OUTPUT_DIR = PROJECT_ROOT / "runs" / "stage3_ab"
DEFAULT_EVIDENCE_CACHE_DIR = PROJECT_ROOT / "cache" / "evidence_bundles"
DEFAULT_AB_CONFIG_PATH = PROJECT_ROOT / "config" / "ab_experiments.json"
DEFAULT_PROD_CONFIG_PATH = PROJECT_ROOT / "config" / "prod.json"

PLACEHOLDER_KEYS = {
    "",
    "your_deepseek_api_key_here",
    "sk-xxx",
    "REPLACE_ME",
}


class AppConfig(BaseModel):
    """Runtime settings loaded from .env and environment variables."""

    deepseek_api_key: str = Field(default="", description="API key for DeepSeek / OpenAI-compatible endpoint")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        description="Base URL for OpenAI-compatible chat completions API",
    )
    deepseek_model: str = Field(default="deepseek-flash", description="Default/cheap model identifier")
    strong_model_1: str = Field(
        default="deepseek-v4-pro",
        description="Strong reasoning flagship model from STRONG_MODEL_1",
    )
    ensemble_models: list[str] = Field(
        default_factory=list,
        description="List of models for Stage 2/3 ensemble; defaults to [deepseek_model] if empty",
    )
    ensemble_samples: int = Field(
        default=2,
        ge=1,
        le=10,
        description="Samples per model in Stage 2 mean ensemble",
    )
    strong_max_tokens: int = Field(default=16384, ge=1024, le=65536)
    strong_timeout_seconds: float = Field(default=180.0, gt=0.0)

    timeout_seconds: float = Field(default=180.0, gt=0.0)
    question_timeout_seconds: float = Field(default=420.0, gt=0.0)
    max_tokens: int = Field(default=4096, ge=64, le=32768)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_concurrency: int = Field(default=3, ge=1, le=64)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_base_delay: float = Field(default=1.0, ge=0.0)

    enable_binary_py_agent: bool = Field(
        default=True,
        description="Enable Python Bayesian verification agent ONLY for binary questions (ENABLE_BINARY_PY_AGENT)",
    )
    live_connector_timeout_seconds: float = Field(
        default=12.0,
        gt=0.0,
        description="Independent per-connector timeout in live retrieval mode",
    )

    prob_min: float = Field(default=0.03, gt=0.0, lt=0.5)
    prob_max: float = Field(default=0.97, gt=0.5, lt=1.0)

    dataset_path: Path = Field(default=DEFAULT_DATASET_PATH)
    output_dir: Path = Field(default=DEFAULT_OUTPUT_DIR)
    evidence_cache_dir: Path = Field(default=DEFAULT_EVIDENCE_CACHE_DIR)
    strict_no_leakage: bool = Field(
        default=True,
        description="Disable any external retrieval source without verified historical time cutoff",
    )

    asknews_client_id: str = Field(default="")
    asknews_client_secret: str = Field(default="")
    tavily_api_key: str = Field(default="")

    metaculus_token: str = Field(default="")
    metaculus_api_base: str = Field(default="https://www.metaculus.com/api")

    telegram_bot_token: str = Field(default="")
    telegram_chat_id: str = Field(default="")

    @model_validator(mode="after")
    def _validate_bounds(self) -> "AppConfig":
        if not (0.0 < self.prob_min < self.prob_max < 1.0):
            raise ValueError(
                f"Expected 0 < prob_min < prob_max < 1, got [{self.prob_min}, {self.prob_max}]"
            )
        self.deepseek_base_url = self.deepseek_base_url.rstrip("/")
        self.metaculus_api_base = self.metaculus_api_base.rstrip("/")
        if not self.ensemble_models:
            self.ensemble_models = [self.deepseek_model]
        return self

    def has_valid_api_key(self) -> bool:
        return self.deepseek_api_key.strip() not in PLACEHOLDER_KEYS


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def _get_csv_list(name: str) -> list[str]:
    raw = os.getenv(name)
    if not raw or not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def load_config(
    env_path: Optional[Path] = None,
    *,
    require_api_key: bool = True,
    dataset_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    evidence_cache_dir: Optional[Path] = None,
    max_concurrency: Optional[int] = None,
    ensemble_samples: Optional[int] = None,
    strict_no_leakage: bool = True,
) -> AppConfig:
    """Load AppConfig from `.env` (if present) and environment variables."""
    target_env = env_path or DEFAULT_ENV_PATH
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    deepseek_model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
    strong_model_1 = os.getenv("STRONG_MODEL_1", "").strip() or "deepseek-v4-pro"
    ensemble_models = _get_csv_list("ENSEMBLE_MODELS") or [deepseek_model]

    cfg = AppConfig(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip()
        or "https://api.deepseek.com/v1",
        deepseek_model=deepseek_model,
        strong_model_1=strong_model_1,
        ensemble_models=ensemble_models,
        ensemble_samples=ensemble_samples
        if ensemble_samples is not None
        else _get_int("ENSEMBLE_SAMPLES", 2),
        strong_max_tokens=_get_int("STRONG_MAX_TOKENS", 16384),
        strong_timeout_seconds=_get_float("STRONG_TIMEOUT_SECONDS", 180.0),
        timeout_seconds=_get_float("LLM_TIMEOUT_SECONDS", 180.0),
        question_timeout_seconds=_get_float("QUESTION_TIMEOUT_SECONDS", 420.0),
        max_tokens=_get_int("LLM_MAX_TOKENS", 4096),
        temperature=_get_float("LLM_TEMPERATURE", 0.2),
        max_concurrency=max_concurrency
        if max_concurrency is not None
        else _get_int("LLM_MAX_CONCURRENCY", 3),
        max_retries=_get_int("LLM_MAX_RETRIES", 3),
        retry_base_delay=_get_float("LLM_RETRY_BASE_DELAY", 1.0),
        enable_binary_py_agent=_get_bool("ENABLE_BINARY_PY_AGENT", True),
        live_connector_timeout_seconds=_get_float("LIVE_CONNECTOR_TIMEOUT_SECONDS", 12.0),
        prob_min=_get_float("PROB_MIN", 0.03),
        prob_max=_get_float("PROB_MAX", 0.97),
        dataset_path=dataset_path or DEFAULT_DATASET_PATH,
        output_dir=output_dir or DEFAULT_OUTPUT_DIR,
        evidence_cache_dir=evidence_cache_dir or DEFAULT_EVIDENCE_CACHE_DIR,
        strict_no_leakage=strict_no_leakage,
        asknews_client_id=os.getenv("ASKNEWS_CLIENT_ID", "").strip(),
        asknews_client_secret=os.getenv("ASKNEWS_CLIENT_SECRET", "").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        metaculus_token=os.getenv("METACULUS_TOKEN", "").strip(),
        metaculus_api_base=os.getenv("METACULUS_API_BASE", "https://www.metaculus.com/api").strip()
        or "https://www.metaculus.com/api",
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
    )

    if require_api_key and not cfg.has_valid_api_key():
        raise RuntimeError(
            "Missing valid DEEPSEEK_API_KEY. Please copy .env.example to .env and fill in "
            "DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, and DEEPSEEK_MODEL (or run with --mock for an offline smoke test)."
        )

    return cfg


def resolve_prod_models(
    config: AppConfig,
    *,
    prod_config_path: Path = DEFAULT_PROD_CONFIG_PATH,
) -> list[str]:
    """Resolve forecasting models: explicit ENSEMBLE_MODELS > config/prod.json > STRONG_MODEL_1."""
    env_ensemble = _get_csv_list("ENSEMBLE_MODELS")
    if env_ensemble:
        return env_ensemble

    if prod_config_path.exists():
        import json

        try:
            data = json.loads(prod_config_path.read_text(encoding="utf-8"))
            fc_models = (data.get("forecasting") or {}).get("models")
            if isinstance(fc_models, list):
                cleaned = [str(m).strip() for m in fc_models if str(m).strip()]
                if cleaned:
                    return cleaned
        except Exception:
            pass

    return [config.strong_model_1]
