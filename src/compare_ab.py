"""Stage 3 A/B comparison report generator & production config selector."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_AB_CONFIG_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_PROD_CONFIG_PATH,
    DEFAULT_STAGE3_OUTPUT_DIR,
)
from src.evaluator import EvalReport, _cdf_quantile, _denormalize_internal
from src.cdf import build_continuous_grid
from src.schemas import (
    DiscretePrediction,
    NumericPrediction,
    PredictionRecord,
    ScalingSpec,
    Stage1Summary,
)

DEFAULT_PRICING: dict[str, dict[str, float]] = {
    "deepseek-flash": {"input": 0.14, "output": 0.28},
    "deepseek-v4-pro": {"input": 0.55, "output": 2.19},
    "deepseek-chat": {"input": 0.27, "output": 1.10},
    "deepseek-reasoner": {"input": 0.55, "output": 2.19},
    "_default": {"input": 0.50, "output": 2.00},
}


class BlowupQuestion(BaseModel):
    post_id: int
    question_type: str
    resolution: str
    baseline_log_score: float
    log_score: float
    diagnosis_category: str


class ExperimentComparisonRow(BaseModel):
    exp_name: str
    description: str = ""
    models: list[str]
    samples_per_model: int = 1
    max_tokens: int = 4096
    timeout_seconds: float = 90.0
    disagreement_shrinkage_k: Optional[float] = None
    enable_python_agent: bool = False
    evidence_lock_sha256: Optional[str] = None

    # Scores
    overall_log_score: float
    overall_baseline_log_score: float
    overall_brier_or_rps: float
    binary_log_score: Optional[float] = None
    numeric_log_score: Optional[float] = None
    discrete_log_score: Optional[float] = None
    mc_log_score: Optional[float] = None
    binary_base_log: Optional[float] = None
    numeric_base_log: Optional[float] = None
    discrete_base_log: Optional[float] = None
    mc_base_log: Optional[float] = None

    # Win rate vs bot_aggregate_reference
    ref_exact_wins: int = 0
    ref_exact_total: int = 0
    ref_exact_win_rate: float = 0.0
    ref_all_wins: int = 0
    ref_all_total: int = 0
    ref_all_win_rate: float = 0.0

    # Blowups (top 3 heaviest single-question penalties)
    extreme_blowup_count: int = 0
    top3_worst_penalties: list[BlowupQuestion] = Field(default_factory=list)

    # Telemetry & Cost
    total_questions: int = 20
    succeeded: int = 20
    failed: int = 0
    llm_failed: int = 0
    cdf_failed: int = 0
    truncation_count: int = 0
    format_retry_questions: int = 0
    format_retry_rate: float = 0.0
    avg_latency_per_question_sec: float = 0.0
    wall_elapsed_sec: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    estimated_total_cost_usd: float = 0.0
    estimated_cost_per_question_usd: float = 0.0
    disagreement_shrunk_count: int = 0
    agent_python_executed_count: int = 0


def _load_pricing(ab_config_path: Optional[Path]) -> dict[str, dict[str, float]]:
    if ab_config_path and ab_config_path.exists():
        try:
            data = json.loads(ab_config_path.read_text(encoding="utf-8"))
            if isinstance(data.get("pricing_usd_per_1m_tokens"), dict):
                merged = dict(DEFAULT_PRICING)
                merged.update(data["pricing_usd_per_1m_tokens"])
                return merged
        except Exception:
            pass
    return DEFAULT_PRICING


def _estimate_record_cost_usd(
    rec: PredictionRecord,
    pricing: dict[str, dict[str, float]],
) -> float:
    """Estimate USD cost from per-member usage (or record usage if Stage 1)."""
    default_rate = pricing.get("_default", {"input": 0.50, "output": 2.00})
    if rec.ensemble_members:
        total = 0.0
        for m in rec.ensemble_members:
            rate = pricing.get(m.model, default_rate)
            total += (m.usage.prompt_tokens / 1_000_000.0) * rate["input"]
            total += (m.usage.completion_tokens / 1_000_000.0) * rate["output"]
        return total
    rate = pricing.get(rec.model, default_rate)
    return (
        (rec.usage.prompt_tokens / 1_000_000.0) * rate["input"]
        + (rec.usage.completion_tokens / 1_000_000.0) * rate["output"]
    )


def _compute_win_rates_vs_ref(
    report: EvalReport,
    records_by_qid: dict[int, PredictionRecord],
    raw_by_qid: dict[int, dict[str, Any]],
) -> tuple[int, int, int, int]:
    """Compute (exact_wins, exact_total, all_wins, all_total) against bot_aggregate_reference.

    - Exact comparison (binary + MC): our log_score > bot_ref_log_score.
    - Extended all-question comparison adds numeric/discrete center comparison:
      for in-bound numeric/discrete, wins if |our_median - y| < |ref_center - y|;
      for above_upper_bound / below_lower_bound, wins if our_median is closer to the breached bound than ref_center.
    """
    exact_wins = 0
    exact_total = 0
    all_wins = 0
    all_total = 0

    for item in report.per_question:
        if item.delta_vs_ref_log_score is not None:
            exact_total += 1
            all_total += 1
            if item.delta_vs_ref_log_score > 0:
                exact_wins += 1
                all_wins += 1
            continue

        # Numeric & discrete center comparison
        q_raw = raw_by_qid.get(item.question_id)
        rec = records_by_qid.get(item.question_id)
        if not q_raw or not rec:
            continue
        ref = q_raw.get("bot_aggregate_reference") or {}
        centers = ref.get("centers") or []
        if not centers or not isinstance(rec.prediction, (NumericPrediction, DiscretePrediction)):
            continue
        scaling = ScalingSpec.model_validate(q_raw.get("scaling") or {})
        grid = build_continuous_grid(scaling, cdf_size=len(rec.prediction.cdf))
        our_med = _cdf_quantile(rec.prediction.cdf, grid, 0.5)
        ref_center = _denormalize_internal(float(centers[0]), scaling)
        all_total += 1

        res_low = item.resolution.strip().lower()
        if res_low == "above_upper_bound":
            if our_med > ref_center:
                all_wins += 1
        elif res_low == "below_lower_bound":
            if our_med < ref_center:
                all_wins += 1
        else:
            try:
                y = float(item.resolution)
                if abs(our_med - y) < abs(ref_center - y):
                    all_wins += 1
            except ValueError:
                pass

    return exact_wins, exact_total, all_wins, all_total


def load_experiment_row(
    exp_dir: Path,
    raw_by_qid: dict[int, dict[str, Any]],
    pricing: dict[str, dict[str, float]],
) -> ExperimentComparisonRow:
    """Load exp_config.json, summary.json, predictions.jsonl, and score_report.json from `exp_dir`."""
    exp_cfg_path = exp_dir / "exp_config.json"
    summary_path = exp_dir / "summary.json"
    preds_path = exp_dir / "predictions.jsonl"
    eval_path = exp_dir / "score_report.json"

    exp_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8")) if exp_cfg_path.exists() else {}
    summary = Stage1Summary.model_validate_json(summary_path.read_text(encoding="utf-8"))
    report = EvalReport.model_validate_json(eval_path.read_text(encoding="utf-8"))
    records = [
        PredictionRecord.model_validate_json(line)
        for line in preds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rec_by_qid = {r.question_id: r for r in records}

    exact_w, exact_t, all_w, all_t = _compute_win_rates_vs_ref(report, rec_by_qid, raw_by_qid)

    # Top 3 heaviest single-question penalties (lowest baseline_log_score)
    sorted_worst = sorted(report.per_question, key=lambda x: x.baseline_log_score)
    top3 = [
        BlowupQuestion(
            post_id=x.post_id,
            question_type=x.question_type,
            resolution=x.resolution,
            baseline_log_score=x.baseline_log_score,
            log_score=x.log_score,
            diagnosis_category=x.diagnosis_category,
        )
        for x in sorted_worst[:3]
    ]
    # Extreme blowup threshold: baseline_log_score < -0.75 (more than ~2x worse than uniform)
    extreme_blowups = sum(1 for x in report.per_question if x.baseline_log_score < -0.75)

    total_cost = sum(_estimate_record_cost_usd(r, pricing) for r in records)
    n_q = max(len(records), 1)
    avg_lat = sum(r.latency_seconds for r in records) / n_q
    trunc_count = sum(1 for r in records if r.truncated)
    fmt_retry_q = sum(1 for r in records if r.format_retries > 0 or r.parse_method != "json")
    shrunk_count = sum(1 for r in records if r.disagreement_shrunk)
    agent_py_count = sum(1 for r in records if r.agent_python_executed)

    bt = report.by_type
    return ExperimentComparisonRow(
        exp_name=exp_cfg.get("name") or exp_dir.name,
        description=exp_cfg.get("description") or "",
        models=exp_cfg.get("resolved_models") or [summary.model],
        samples_per_model=int(exp_cfg.get("samples_per_model", 1)),
        max_tokens=int(exp_cfg.get("max_tokens", 4096)),
        timeout_seconds=float(exp_cfg.get("timeout_seconds", 90.0)),
        disagreement_shrinkage_k=exp_cfg.get("disagreement_shrinkage_k"),
        enable_python_agent=bool(exp_cfg.get("enable_python_agent", False)),
        evidence_lock_sha256=exp_cfg.get("evidence_lock_sha256") or summary.evidence_lock_sha256,
        overall_log_score=report.overall_mean_log_score,
        overall_baseline_log_score=report.overall_mean_baseline_log_score,
        overall_brier_or_rps=report.overall_mean_brier_or_rps,
        binary_log_score=bt["binary"].mean_log_score if "binary" in bt else None,
        numeric_log_score=bt["numeric"].mean_log_score if "numeric" in bt else None,
        discrete_log_score=bt["discrete"].mean_log_score if "discrete" in bt else None,
        mc_log_score=bt["multiple_choice"].mean_log_score if "multiple_choice" in bt else None,
        binary_base_log=bt["binary"].mean_baseline_log_score if "binary" in bt else None,
        numeric_base_log=bt["numeric"].mean_baseline_log_score if "numeric" in bt else None,
        discrete_base_log=bt["discrete"].mean_baseline_log_score if "discrete" in bt else None,
        mc_base_log=bt["multiple_choice"].mean_baseline_log_score if "multiple_choice" in bt else None,
        ref_exact_wins=exact_w,
        ref_exact_total=exact_t,
        ref_exact_win_rate=round(exact_w / max(exact_t, 1), 4),
        ref_all_wins=all_w,
        ref_all_total=all_t,
        ref_all_win_rate=round(all_w / max(all_t, 1), 4),
        extreme_blowup_count=extreme_blowups,
        top3_worst_penalties=top3,
        total_questions=summary.total_questions,
        succeeded=summary.succeeded,
        failed=summary.failed,
        llm_failed=summary.llm_failed,
        cdf_failed=summary.cdf_checked - summary.cdf_passed,
        truncation_count=trunc_count,
        format_retry_questions=fmt_retry_q,
        format_retry_rate=round(fmt_retry_q / n_q, 4),
        avg_latency_per_question_sec=round(avg_lat, 2),
        wall_elapsed_sec=round(summary.total_elapsed_seconds, 2),
        total_prompt_tokens=summary.total_prompt_tokens,
        total_completion_tokens=summary.total_completion_tokens,
        total_tokens=summary.total_tokens,
        estimated_total_cost_usd=round(total_cost, 5),
        estimated_cost_per_question_usd=round(total_cost / n_q, 5),
        disagreement_shrunk_count=shrunk_count,
        agent_python_executed_count=agent_py_count,
    )


def select_winning_experiment(rows: list[ExperimentComparisonRow]) -> ExperimentComparisonRow:
    """Select the production winner balancing zero reliability errors + highest baseline_log_score."""
    healthy = [
        r for r in rows if r.failed == 0 and r.llm_failed == 0 and r.cdf_failed == 0 and r.truncation_count == 0
    ]
    pool = healthy if healthy else rows
    # Rank by overall_baseline_log_score (primary), then lower blowups, then lower Brier/RPS.
    return max(
        pool,
        key=lambda r: (
            r.overall_baseline_log_score,
            -r.extreme_blowup_count,
            -r.overall_brier_or_rps,
            -r.estimated_cost_per_question_usd,
        ),
    )


def build_prod_config(
    winner: ExperimentComparisonRow,
    all_rows: list[ExperimentComparisonRow],
) -> dict[str, Any]:
    """Build `config/prod.json` for tournament deployment."""
    return {
        "schema_version": "1.0",
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "winning_experiment": winner.exp_name,
        "selection_rationale": (
            f"Selected `{winner.exp_name}` ({', '.join(winner.models)}) with "
            f"Baseline Log Score {winner.overall_baseline_log_score:+.4f}, "
            f"Log Score {winner.overall_log_score:+.4f}, Brier/RPS {winner.overall_brier_or_rps:.4f}, "
            f"zero truncations ({winner.truncation_count}), zero timeouts/failures ({winner.failed + winner.llm_failed}), "
            f"zero CDF failures ({winner.cdf_failed}), and estimated ${winner.estimated_cost_per_question_usd:.4f}/question."
        ),
        "evidence_lock_sha256": winner.evidence_lock_sha256,
        "forecasting": {
            "mode": "two_stage_with_evidence",
            "models": winner.models,
            "samples_per_model": winner.samples_per_model,
            "max_tokens": winner.max_tokens,
            "timeout_seconds": winner.timeout_seconds,
            "temperature": 0.2,
            "max_format_retries": 1,
            "disagreement_shrinkage_k": winner.disagreement_shrinkage_k,
            "enable_python_agent": winner.enable_python_agent,
            "prob_min": 0.03,
            "prob_max": 0.97,
        },
        "retrieval": {
            "strict_no_leakage": True,
            "use_cached_bundles_for_backtest": True,
            "compression_model": "deepseek-flash",
            "connectors": [
                "question_embedded_context",
                "historical_finance_macro_fred",
                "general_news_search",
                "official_resolution_page",
                "prediction_market_anchor",
            ],
        },
        "metaculus": {
            "practice_tournament_slug": "bot-testing-area",
            "practice_project_id": 32977,
            "is_private_comment": True,
            "skip_if_exists": True,
            "dry_run_default": True,
        },
        "benchmark_summary": {
            r.exp_name: {
                "overall_log_score": r.overall_log_score,
                "overall_baseline_log_score": r.overall_baseline_log_score,
                "overall_brier_or_rps": r.overall_brier_or_rps,
                "estimated_cost_per_question_usd": r.estimated_cost_per_question_usd,
                "truncation_count": r.truncation_count,
                "cdf_failed": r.cdf_failed,
            }
            for r in all_rows
        },
    }


def render_ab_comparison_markdown(
    rows: list[ExperimentComparisonRow],
    winner: ExperimentComparisonRow,
) -> str:
    """Render comprehensive Stage 3 A/B comparison Markdown report."""
    lock_hashes = sorted({r.evidence_lock_sha256 for r in rows if r.evidence_lock_sha256})
    lock_note = (
        f"`{lock_hashes[0]}`（所有实验组严格一致）"
        if len(lock_hashes) == 1
        else f"`{lock_hashes}`（注意：存在不同缓存指纹）"
    )

    lines: list[str] = [
        "# Stage 3 控制变量 A/B 对比评测报告",
        "",
        f"- **生成时间 (UTC)**：`{datetime.now(timezone.utc).isoformat()}`",
        f"- **锁死证据包 SHA-256**：{lock_note}",
        f"- **推荐胜出配置**：`{winner.exp_name}`（模型 `{', '.join(winner.models)}`，已写入 `config/prod.json`）",
        "",
        "## 1. 总分与分题型均分对比",
        "",
        "> `Baseline Log` 为相对均匀先验的对数似然比（`0` = 均匀先验，四类题型同尺度可比，越高越好）；`Log Score` 为各题型原始自然对数分；`Brier/RPS` 越低越好。",
        "",
        "| 实验组 | 模型配置 | Overall Base Log | Overall Log | Brier/RPS | Binary Log | Numeric Log | Discrete Log | MC Log |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        tag = " **(Winner)**" if r.exp_name == winner.exp_name else ""
        models_str = " + ".join(r.models)
        if r.disagreement_shrinkage_k is not None:
            models_str += f" (k={r.disagreement_shrinkage_k})"
        if r.enable_python_agent:
            models_str += " + PyAgent"
        fmt = lambda v: f"{v:+.4f}" if v is not None else "-"
        lines.append(
            f"| `{r.exp_name}`{tag} | {models_str} | **{r.overall_baseline_log_score:+.4f}** | "
            f"{r.overall_log_score:+.4f} | {r.overall_brier_or_rps:.4f} | "
            f"{fmt(r.binary_log_score)} | {fmt(r.numeric_log_score)} | "
            f"{fmt(r.discrete_log_score)} | {fmt(r.mc_log_score)} |"
        )

    lines.extend(
        [
            "",
            "## 2. 胜率、稳定性、耗时与成本对比",
            "",
            "| 实验组 | vs Ref 胜率 (Bin+MC 精确) | vs Ref 胜率 (全20题) | 极端爆仓数 (BaseLog<-0.75) | 截断数 | 超时/丢题 | CDF失败 | 格式/容错触发率 | 单题均耗时 | 总 Token | 估算单题成本 (USD) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rows:
        lines.append(
            f"| `{r.exp_name}` | {r.ref_exact_wins}/{r.ref_exact_total} ({r.ref_exact_win_rate:.0%}) | "
            f"{r.ref_all_wins}/{r.ref_all_total} ({r.ref_all_win_rate:.0%}) | "
            f"{r.extreme_blowup_count} | {r.truncation_count} | {r.failed + r.llm_failed} | "
            f"{r.cdf_failed} | {r.format_retry_questions}/{r.total_questions} ({r.format_retry_rate:.0%}) | "
            f"{r.avg_latency_per_question_sec:.2f}s | {r.total_tokens:,} | **${r.estimated_cost_per_question_usd:.4f}** |"
        )

    lines.extend(
        [
            "",
            "## 3. 各实验组单题扣分最重的 3 题（极端爆仓诊断）",
            "",
        ]
    )
    for r in rows:
        lines.append(f"### `{r.exp_name}`")
        extra_bits = []
        if r.disagreement_shrinkage_k is not None:
            extra_bits.append(f"跨 50% 分歧收缩触发 `{r.disagreement_shrunk_count}` 题")
        if r.enable_python_agent:
            extra_bits.append(f"Python 沙箱校验执行 `{r.agent_python_executed_count}/{r.total_questions}` 题")
        if extra_bits:
            lines.append("- 运行特征：" + "；".join(extra_bits))
        lines.append("")
        lines.append("| 排名 | Post ID | 题型 | 真实结算 | Baseline Log | Log Score | 归因 |")
        lines.append("| ---: | ---: | --- | --- | ---: | ---: | --- |")
        for idx, b in enumerate(r.top3_worst_penalties, 1):
            lines.append(
                f"| {idx} | #{b.post_id} | `{b.question_type}` | `{b.resolution}` | "
                f"{b.baseline_log_score:+.4f} | {b.log_score:+.4f} | {b.diagnosis_category} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. 胜出配置结论与生产建议",
            "",
            f"- **推荐配置**：`{winner.exp_name}`（写入 `config/prod.json`）",
            f"- **核心依据**：Baseline Log `{winner.overall_baseline_log_score:+.4f}`、Log Score `{winner.overall_log_score:+.4f}`、Brier/RPS `{winner.overall_brier_or_rps:.4f}`；零 `max_tokens` 截断（`{winner.truncation_count}`）、零超时丢题（`{winner.failed + winner.llm_failed}`）、零 CDF 校验失败（`{winner.cdf_failed}`），估算单题成本 `${winner.estimated_cost_per_question_usd:.4f}`（单场 50 题约 `${winner.estimated_cost_per_question_usd * 50:.2f}`）。",
            "- **跨家族扩展**：生产环境若补充 OpenAI / Anthropic / Gemini API Key，可直接在 `.env` 的 `ENSEMBLE_MODELS` 注入 2–3 个跨家族模型并沿用 `k=0.8` 跨 50% 分歧收缩策略。",
            "",
        ]
    )
    return "\n".join(lines)


def compare_experiments(
    stage3_dir: Path = DEFAULT_STAGE3_OUTPUT_DIR,
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    ab_config_path: Path = DEFAULT_AB_CONFIG_PATH,
    prod_config_path: Optional[Path] = DEFAULT_PROD_CONFIG_PATH,
    experiment_names: Optional[list[str]] = None,
) -> tuple[list[ExperimentComparisonRow], ExperimentComparisonRow]:
    """Compare completed experiments under `stage3_dir`, write `ab_comparison.md` and `config/prod.json`."""
    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    raw_questions = raw_data.get("questions") if isinstance(raw_data, dict) else raw_data
    raw_by_qid = {int(q["question_id"]): q for q in raw_questions}
    pricing = _load_pricing(ab_config_path)

    if experiment_names:
        exp_dirs = [stage3_dir / name for name in experiment_names if (stage3_dir / name).is_dir()]
    else:
        exp_dirs = sorted(
            [
                d
                for d in stage3_dir.iterdir()
                if d.is_dir() and (d / "score_report.json").exists() and (d / "summary.json").exists()
            ],
            key=lambda p: p.name,
        )

    if not exp_dirs:
        raise FileNotFoundError(f"No completed experiment folders found under {stage3_dir}")

    rows = [load_experiment_row(d, raw_by_qid, pricing) for d in exp_dirs]
    winner = select_winning_experiment(rows)

    stage3_dir.mkdir(parents=True, exist_ok=True)
    md_text = render_ab_comparison_markdown(rows, winner)
    (stage3_dir / "ab_comparison.md").write_text(md_text, encoding="utf-8")
    (stage3_dir / "ab_comparison.json").write_text(
        json.dumps(
            {
                "winner": winner.exp_name,
                "experiments": [r.model_dump() for r in rows],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    if prod_config_path is not None:
        prod_config_path.parent.mkdir(parents=True, exist_ok=True)
        prod_cfg = build_prod_config(winner, rows)
        prod_config_path.write_text(
            json.dumps(prod_cfg, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return rows, winner


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare Stage 3 A/B experiments and write ab_comparison.md.")
    parser.add_argument("--stage3-dir", type=Path, default=DEFAULT_STAGE3_OUTPUT_DIR)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--ab-config", type=Path, default=DEFAULT_AB_CONFIG_PATH)
    parser.add_argument("--prod-config", type=Path, default=DEFAULT_PROD_CONFIG_PATH)
    parser.add_argument("--experiments", nargs="*", default=None)
    args = parser.parse_args(argv)

    rows, winner = compare_experiments(
        stage3_dir=args.stage3_dir,
        dataset_path=args.dataset,
        ab_config_path=args.ab_config,
        prod_config_path=args.prod_config,
        experiment_names=args.experiments,
    )
    print(f"Compared {len(rows)} experiments. Winner: {winner.exp_name}")
    print(f"Wrote: {args.stage3_dir / 'ab_comparison.md'} & {args.prod_config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
