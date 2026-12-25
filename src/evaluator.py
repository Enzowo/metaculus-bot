"""Offline evaluator for Metaculus FutureEval predictions.

This is the ONLY module in the repository permitted to read ground-truth
`resolution`, `actual_resolve_time`, and `bot_aggregate_reference` fields
from the benchmark dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.cdf import build_continuous_grid, resolve_target_cdf_length
from src.config import DEFAULT_DATASET_PATH, DEFAULT_EVIDENCE_CACHE_DIR, DEFAULT_STAGE2_OUTPUT_DIR
from src.schemas import (
    BinaryPrediction,
    DiscretePrediction,
    MultipleChoicePrediction,
    NumericPrediction,
    PredictionRecord,
    QuestionType,
    ScalingSpec,
)

PROB_CLIP_MIN = 0.001
PROB_CLIP_MAX = 0.999
UNIFORM_OPEN_TAIL = 0.05


def _clip_prob(p: float, lo: float = PROB_CLIP_MIN, hi: float = PROB_CLIP_MAX) -> float:
    return min(max(float(p), lo), hi)


def _denormalize_internal(t: float, scaling: ScalingSpec) -> float:
    """Convert Metaculus internal [0, 1] scaled coordinate into real question units."""
    r_min = scaling.range_min if scaling.range_min is not None else scaling.nominal_min
    r_max = scaling.range_max if scaling.range_max is not None else scaling.nominal_max
    if r_min is None or r_max is None or r_max <= r_min:
        return t
    zp = scaling.zero_point
    if zp is not None and (r_min - zp) > 0 and (r_max - zp) > 0:
        ratio = (r_max - zp) / (r_min - zp)
        return zp + (r_min - zp) * (ratio**t)
    return r_min + t * (r_max - r_min)


def _cdf_quantile(cdf: list[float], grid: list[float], target_p: float) -> float:
    """Invert a monotonic CDF on `grid` to get approximate value at probability `target_p`."""
    if not cdf or not grid or len(cdf) != len(grid):
        return math.nan
    if target_p <= cdf[0]:
        return grid[0]
    if target_p >= cdf[-1]:
        return grid[-1]
    for i in range(1, len(cdf)):
        if cdf[i] >= target_p:
            c0, c1 = cdf[i - 1], cdf[i]
            g0, g1 = grid[i - 1], grid[i]
            if c1 <= c0:
                return g1
            frac = (target_p - c0) / (c1 - c0)
            return g0 + frac * (g1 - g0)
    return grid[-1]


def _cdf_rps(cdf: list[float], grid: list[float], resolution: str) -> float:
    """Ranked Probability Score (CDF Brier) in [0, 1], lower is better."""
    low = resolution.strip().lower()
    if low == "below_lower_bound":
        return sum((c - 1.0) ** 2 for c in cdf) / len(cdf)
    if low == "above_upper_bound":
        return sum((c - 0.0) ** 2 for c in cdf) / len(cdf)
    y = float(resolution)
    total = 0.0
    for c, gx in zip(cdf, grid):
        indicator = 1.0 if gx >= y else 0.0
        total += (c - indicator) ** 2
    return total / len(cdf)


class QuestionEvalResult(BaseModel):
    post_id: int
    question_id: int
    title: str
    question_type: QuestionType
    resolution: str
    log_score: float
    baseline_log_score: float
    brier_or_rps: float
    our_summary: str
    bot_ref_summary: str
    bot_ref_log_score: Optional[float] = None
    bot_ref_brier: Optional[float] = None
    delta_vs_ref_log_score: Optional[float] = None
    parse_method: str = "json"
    has_external_evidence: bool = False
    diagnosis_category: str = ""
    diagnosis_detail: str = ""


class TypeScoreSummary(BaseModel):
    count: int
    mean_log_score: float
    mean_baseline_log_score: float
    mean_brier_or_rps: float
    ref_mean_log_score: Optional[float] = None
    ref_mean_brier: Optional[float] = None


class EvalReport(BaseModel):
    predictions_path: str
    dataset_path: str
    evaluated_at_utc: str
    total_evaluated: int
    missing_questions: list[int] = Field(default_factory=list)
    overall_mean_log_score: float
    overall_mean_baseline_log_score: float
    overall_mean_brier_or_rps: float
    by_type: dict[str, TypeScoreSummary]
    worst_5: list[QuestionEvalResult]
    per_question: list[QuestionEvalResult]


def _load_evidence_external_flag(
    evidence_dir: Optional[Path],
    post_id: int,
    bundle_path_hint: Optional[str],
) -> tuple[bool, list[str]]:
    """Inspect cached evidence bundle (if available) to check whether external sources contributed."""
    candidates: list[Path] = []
    if bundle_path_hint:
        candidates.append(Path(bundle_path_hint))
    if evidence_dir is not None:
        candidates.append(evidence_dir / f"{post_id}.json")

    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                items = data.get("items") or []
                ext = any(it.get("category") != "question_embedded_context" for it in items)
                gaps = (data.get("summary") or {}).get("information_gaps") or []
                return ext, [str(g) for g in gaps]
            except Exception:
                continue
    return False, []


def _diagnose_question(
    *,
    q_raw: dict[str, Any],
    rec: PredictionRecord,
    baseline_log_score: float,
    has_external_evidence: bool,
    info_gaps: list[str],
    bot_ref_log_score: Optional[float],
    ref_center_real: Optional[float],
    our_median: Optional[float],
    our_p10: Optional[float],
    our_p90: Optional[float],
    tail_prob_hit: Optional[float],
) -> tuple[str, str]:
    """Classify penalty cause into 检索缺失 / 分布过窄 / 概率过自信."""
    q_type = rec.question_type
    res_str = str(q_raw.get("resolution", "")).strip()
    pred = rec.prediction

    if q_type == "binary" and isinstance(pred, BinaryPrediction):
        y = 1.0 if res_str.lower() == "yes" else 0.0
        p_true = pred.probability if y == 1.0 else (1.0 - pred.probability)
        ref_p = float((q_raw.get("bot_aggregate_reference") or {}).get("centers", [0.5])[0])
        ref_true = ref_p if y == 1.0 else (1.0 - ref_p)

        if p_true < 0.18 and (ref_true - p_true) >= 0.08:
            return (
                "概率过自信",
                f"对真实结果仅给 {p_true:.3f}（过自信），而聚合参考中心给 {ref_true:.3f}。",
            )
        if not has_external_evidence and abs(pred.probability - ref_p) >= 0.15:
            return (
                "检索缺失",
                f"无外部实时检索（预测 {pred.probability:.3f} vs 参考中心 {ref_p:.3f}），缺少最新动态导致偏移。",
            )
        if p_true < 0.25:
            return (
                "概率过自信",
                f"对真实结果给概率偏低 ({p_true:.3f})，扣分较重（参考中心为 {ref_true:.3f}）。",
            )
        return (
            "检索缺失" if not has_external_evidence else "概率过自信",
            f"预测 {pred.probability:.3f}，真实结果 {res_str}（参考中心 {ref_p:.3f}）。",
        )

    if q_type == "multiple_choice" and isinstance(pred, MultipleChoicePrediction):
        p_true = pred.probabilities.get(res_str, 0.0)
        opts = q_raw.get("options") or []
        ref_centers = (q_raw.get("bot_aggregate_reference") or {}).get("centers") or []
        ref_true = ref_centers[opts.index(res_str)] if res_str in opts and len(ref_centers) == len(opts) else None

        if p_true < 0.15 and (ref_true is None or ref_true - p_true >= 0.10):
            return (
                "概率过自信",
                f"给中选选项 '{res_str}' 的概率仅 {p_true:.3f}（参考中心 {ref_true:.3f}），过度集中于其他选项。"
                if ref_true is not None
                else f"给中选选项 '{res_str}' 的概率仅 {p_true:.3f}。",
            )
        if not has_external_evidence and ref_true is not None and abs(p_true - ref_true) >= 0.15:
            return (
                "检索缺失",
                f"无外部检索导致对 '{res_str}' 估计为 {p_true:.3f}，明显偏离参考中心 {ref_true:.3f}。",
            )
        return (
            "概率过自信",
            f"中选选项 '{res_str}' 概率 {p_true:.3f}，相对均匀基线得分 {baseline_log_score:+.3f}。",
        )

    # Numeric & Discrete
    is_oob = res_str.lower() in ("above_upper_bound", "below_lower_bound")
    if is_oob:
        if tail_prob_hit is not None and tail_prob_hit < 0.05:
            return (
                "分布过窄",
                f"真实结果为超界结算 '{res_str}'，但尾部概率仅 {tail_prob_hit:.4f}，开放边界尾部留白严重不足。",
            )
        return (
            "分布过窄" if (tail_prob_hit or 0.0) < 0.12 else "检索缺失",
            f"超界结算 '{res_str}'，尾部概率 {tail_prob_hit:.4f}（外部检索可用={has_external_evidence}）。",
        )

    try:
        y_val = float(res_str)
    except ValueError:
        return ("检索缺失", f"非数值结算 '{res_str}'。")

    outside_80 = (
        our_p10 is not None
        and our_p90 is not None
        and (y_val < our_p10 or y_val > our_p90)
    )
    if outside_80:
        if (
            not has_external_evidence
            and ref_center_real is not None
            and our_median is not None
            and abs(our_median - y_val) > 1.5 * abs(ref_center_real - y_val)
        ):
            return (
                "检索缺失",
                f"真值 {y_val:g} 落在预测 80% 区间 [{our_p10:g}, {our_p90:g}] 之外；"
                f"中位数 {our_median:g} 明显偏离参考中心 {ref_center_real:g}（缺外部实时数据）。",
            )
        return (
            "分布过窄",
            f"真值 {y_val:g} 落在预测 80% 区间 [{our_p10:g}, {our_p90:g}] 之外（中位数 {our_median:g}，参考中心 {ref_center_real:g}）。"
            if ref_center_real is not None and our_median is not None
            else f"真值 {y_val:g} 落在预测 80% 区间 [{our_p10:g}, {our_p90:g}] 之外。",
        )

    if not has_external_evidence and info_gaps:
        return (
            "检索缺失",
            f"真值 {y_val:g} 位于预测区间内，但缺少外部实时数据（{info_gaps[0][:80]}）。",
        )
    return (
        "分布过窄",
        f"真值 {y_val:g} 处密度偏低（中位数 {our_median:g}，参考中心 {ref_center_real:g}）。"
        if ref_center_real is not None and our_median is not None
        else f"真值 {y_val:g} 处密度偏低。",
    )


def evaluate_predictions(
    predictions_path: Path,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    output_dir: Optional[Path] = None,
    evidence_dir: Optional[Path] = DEFAULT_EVIDENCE_CACHE_DIR,
) -> EvalReport:
    """Evaluate a `predictions.jsonl` file against ground truth in `dataset_path`."""
    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    raw_questions = raw_data.get("questions") if isinstance(raw_data, dict) else raw_data
    q_by_qid = {int(q["question_id"]): q for q in raw_questions}
    q_by_pid = {int(q["post_id"]): q for q in raw_questions}

    records: list[PredictionRecord] = []
    for line in predictions_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(PredictionRecord.model_validate_json(line))

    rec_by_qid = {r.question_id: r for r in records}
    missing_qids = [qid for qid in q_by_qid if qid not in rec_by_qid]

    results: list[QuestionEvalResult] = []
    for q_raw in raw_questions:
        qid = int(q_raw["question_id"])
        pid = int(q_raw["post_id"])
        rec = rec_by_qid.get(qid)
        if rec is None:
            continue

        q_type: QuestionType = q_raw["type"]
        res_str = str(q_raw.get("resolution", "")).strip()
        ref = q_raw.get("bot_aggregate_reference") or {}
        ref_centers = ref.get("centers") or []
        ref_lo = ref.get("interval_lower_bounds") or []
        ref_hi = ref.get("interval_upper_bounds") or []

        has_ext, info_gaps = _load_evidence_external_flag(
            evidence_dir,
            pid,
            rec.evidence_bundle_path,
        )

        pred = rec.prediction
        bot_ref_log: Optional[float] = None
        bot_ref_brier: Optional[float] = None
        delta_ref: Optional[float] = None
        ref_center_real: Optional[float] = None
        our_median: Optional[float] = None
        our_p10: Optional[float] = None
        our_p90: Optional[float] = None
        tail_prob_hit: Optional[float] = None

        if q_type == "binary" and isinstance(pred, BinaryPrediction):
            y = 1.0 if res_str.lower() == "yes" else 0.0
            p = _clip_prob(pred.probability)
            p_true = p if y == 1.0 else (1.0 - p)
            log_score = math.log(p_true)
            baseline_log = log_score - math.log(0.5)
            brier = (p - y) ** 2
            our_summary = f"P(Yes)={pred.probability:.3f}"

            if ref_centers:
                rp = _clip_prob(float(ref_centers[0]))
                rp_true = rp if y == 1.0 else (1.0 - rp)
                bot_ref_log = math.log(rp_true)
                bot_ref_brier = (rp - y) ** 2
                delta_ref = log_score - bot_ref_log
                bot_ref_summary = f"center={rp:.3f}"
                if ref_lo and ref_hi:
                    bot_ref_summary += f" [{float(ref_lo[0]):.2f}, {float(ref_hi[0]):.2f}]"
            else:
                bot_ref_summary = "N/A"

        elif q_type == "multiple_choice" and isinstance(pred, MultipleChoicePrediction):
            options: list[str] = list(q_raw.get("options") or pred.probabilities.keys())
            k = max(len(options), 1)
            lower_map = {opt.strip().lower(): prob for opt, prob in pred.probabilities.items()}
            raw_p_true = pred.probabilities.get(res_str)
            if raw_p_true is None:
                raw_p_true = lower_map.get(res_str.strip().lower(), PROB_CLIP_MIN)
            p_true = _clip_prob(raw_p_true)
            log_score = math.log(p_true)
            baseline_log = log_score - math.log(1.0 / k)

            brier = 0.0
            for opt in options:
                pv = pred.probabilities.get(opt, lower_map.get(opt.strip().lower(), 0.0))
                yv = 1.0 if opt.strip().lower() == res_str.strip().lower() else 0.0
                brier += (pv - yv) ** 2

            top_opt = max(pred.probabilities.items(), key=lambda kv: kv[1])
            our_summary = f"P(true)={p_true:.3f} (top: {top_opt[0][:18]}={top_opt[1]:.2f})"

            if len(ref_centers) == len(options):
                r_total = sum(max(float(c), 0.0) for c in ref_centers) or 1.0
                r_probs = [max(float(c), 0.0) / r_total for c in ref_centers]
                idx_true = next(
                    (i for i, o in enumerate(options) if o.strip().lower() == res_str.strip().lower()),
                    None,
                )
                if idx_true is not None:
                    rp_true = _clip_prob(r_probs[idx_true])
                    bot_ref_log = math.log(rp_true)
                    bot_ref_brier = sum(
                        (r_probs[i] - (1.0 if i == idx_true else 0.0)) ** 2
                        for i in range(len(options))
                    )
                    delta_ref = log_score - bot_ref_log
                    bot_ref_summary = f"P(true)={rp_true:.3f}"
                else:
                    bot_ref_summary = "N/A"
            else:
                bot_ref_summary = "N/A"

        elif q_type in ("numeric", "discrete") and isinstance(
            pred, (NumericPrediction, DiscretePrediction)
        ):
            scaling = ScalingSpec.model_validate(q_raw.get("scaling") or {})
            open_lo = bool(q_raw.get("open_lower_bound", scaling.open_lower_bound))
            open_hi = bool(q_raw.get("open_upper_bound", scaling.open_upper_bound))
            target_len = resolve_target_cdf_length(q_raw)
            if len(pred.cdf) != target_len:
                raise ValueError(
                    f"CDF length mismatch in predictions.jsonl for post_id={pid} "
                    f"(qid={qid}, type={q_type}): expected {target_len}, got {len(pred.cdf)}"
                )
            grid = build_continuous_grid(scaling, cdf_size=target_len)
            num_bins = max(len(grid) - 1, 1)

            our_p10 = _cdf_quantile(pred.cdf, grid, 0.10)
            our_median = _cdf_quantile(pred.cdf, grid, 0.50)
            our_p90 = _cdf_quantile(pred.cdf, grid, 0.90)
            brier = _cdf_rps(pred.cdf, grid, res_str)

            res_low = res_str.lower()
            if q_type == "numeric":
                if res_low == "below_lower_bound":
                    tail_prob_hit = _clip_prob(pred.cdf[0])
                    log_score = math.log(tail_prob_hit)
                    baseline_log = log_score - math.log(UNIFORM_OPEN_TAIL)
                elif res_low == "above_upper_bound":
                    tail_prob_hit = _clip_prob(1.0 - pred.cdf[-1])
                    log_score = math.log(tail_prob_hit)
                    baseline_log = log_score - math.log(UNIFORM_OPEN_TAIL)
                else:
                    y_val = float(res_str)
                    if y_val < grid[0]:
                        tail_prob_hit = _clip_prob(pred.cdf[0])
                        log_score = math.log(tail_prob_hit)
                        baseline_log = log_score - math.log(UNIFORM_OPEN_TAIL)
                    elif y_val > grid[-1]:
                        tail_prob_hit = _clip_prob(1.0 - pred.cdf[-1])
                        log_score = math.log(tail_prob_hit)
                        baseline_log = log_score - math.log(UNIFORM_OPEN_TAIL)
                    else:
                        # Locate containing bin on the `target_len`-point grid.
                        bin_idx = len(grid) - 2
                        for i in range(len(grid) - 1):
                            if grid[i] <= y_val <= grid[i + 1]:
                                bin_idx = i
                                break
                        pmf_bin = max(pred.cdf[bin_idx + 1] - pred.cdf[bin_idx], 0.0)
                        pdf_norm = min(max(pmf_bin * num_bins, PROB_CLIP_MIN), float(num_bins))
                        log_score = math.log(pdf_norm)
                        # Uniform density on internal [0, 1] has pdf=1.0 -> log(1)=0.0.
                        baseline_log = log_score
            else:
                # Discrete: evaluate directly on native `target_len` grid (`num_bins` bins + open bounds).
                open_tail_mass = (UNIFORM_OPEN_TAIL if open_lo else 0.0) + (
                    UNIFORM_OPEN_TAIL if open_hi else 0.0
                )
                uniform_bin_p = max((1.0 - open_tail_mass) / num_bins, 1e-4)

                if res_low == "below_lower_bound":
                    tail_prob_hit = _clip_prob(pred.cdf[0])
                    log_score = math.log(tail_prob_hit)
                    baseline_log = log_score - math.log(UNIFORM_OPEN_TAIL)
                elif res_low == "above_upper_bound":
                    tail_prob_hit = _clip_prob(1.0 - pred.cdf[-1])
                    log_score = math.log(tail_prob_hit)
                    baseline_log = log_score - math.log(UNIFORM_OPEN_TAIL)
                else:
                    y_val = float(res_str)
                    if y_val < grid[0]:
                        tail_prob_hit = _clip_prob(pred.cdf[0])
                        log_score = math.log(tail_prob_hit)
                        baseline_log = log_score - math.log(UNIFORM_OPEN_TAIL)
                    elif y_val > grid[-1]:
                        tail_prob_hit = _clip_prob(1.0 - pred.cdf[-1])
                        log_score = math.log(tail_prob_hit)
                        baseline_log = log_score - math.log(UNIFORM_OPEN_TAIL)
                    else:
                        bin_idx = len(grid) - 2
                        for i in range(len(grid) - 1):
                            if grid[i] <= y_val <= grid[i + 1]:
                                bin_idx = i
                                break
                        p_bin = _clip_prob(pred.cdf[bin_idx + 1] - pred.cdf[bin_idx], lo=5e-4)
                        log_score = math.log(p_bin)
                        baseline_log = log_score - math.log(uniform_bin_p)

            our_summary = f"med={our_median:.4g} [{our_p10:.4g}, {our_p90:.4g}]"
            if res_low == "above_upper_bound":
                our_summary += f" (P>max={1.0 - pred.cdf[-1]:.3f})"
            elif res_low == "below_lower_bound":
                our_summary += f" (P<min={pred.cdf[0]:.3f})"

            if ref_centers:
                ref_center_real = _denormalize_internal(float(ref_centers[0]), scaling)
                bot_ref_summary = f"center={ref_center_real:.4g}"
                if ref_lo and ref_hi:
                    r_l = _denormalize_internal(float(ref_lo[0]), scaling)
                    r_h = _denormalize_internal(float(ref_hi[0]), scaling)
                    bot_ref_summary += f" [{r_l:.4g}, {r_h:.4g}]"
            else:
                bot_ref_summary = "N/A"
        else:
            continue

        diag_cat, diag_detail = _diagnose_question(
            q_raw=q_raw,
            rec=rec,
            baseline_log_score=baseline_log,
            has_external_evidence=has_ext,
            info_gaps=info_gaps,
            bot_ref_log_score=bot_ref_log,
            ref_center_real=ref_center_real,
            our_median=our_median,
            our_p10=our_p10,
            our_p90=our_p90,
            tail_prob_hit=tail_prob_hit,
        )

        results.append(
            QuestionEvalResult(
                post_id=pid,
                question_id=qid,
                title=q_raw["title"],
                question_type=q_type,
                resolution=res_str,
                log_score=round(log_score, 6),
                baseline_log_score=round(baseline_log, 6),
                brier_or_rps=round(brier, 6),
                our_summary=our_summary,
                bot_ref_summary=bot_ref_summary,
                bot_ref_log_score=round(bot_ref_log, 6) if bot_ref_log is not None else None,
                bot_ref_brier=round(bot_ref_brier, 6) if bot_ref_brier is not None else None,
                delta_vs_ref_log_score=round(delta_ref, 6) if delta_ref is not None else None,
                parse_method=rec.parse_method,
                has_external_evidence=has_ext,
                diagnosis_category=diag_cat,
                diagnosis_detail=diag_detail,
            )
        )

    if not results:
        raise ValueError(f"No matching questions evaluated from {predictions_path}")

    grouped: dict[str, list[QuestionEvalResult]] = defaultdict(list)
    for r in results:
        grouped[r.question_type].append(r)

    by_type: dict[str, TypeScoreSummary] = {}
    for q_type, items in sorted(grouped.items()):
        n = len(items)
        ref_logs = [x.bot_ref_log_score for x in items if x.bot_ref_log_score is not None]
        ref_briers = [x.bot_ref_brier for x in items if x.bot_ref_brier is not None]
        by_type[q_type] = TypeScoreSummary(
            count=n,
            mean_log_score=round(sum(x.log_score for x in items) / n, 6),
            mean_baseline_log_score=round(sum(x.baseline_log_score for x in items) / n, 6),
            mean_brier_or_rps=round(sum(x.brier_or_rps for x in items) / n, 6),
            ref_mean_log_score=round(sum(ref_logs) / len(ref_logs), 6) if ref_logs else None,
            ref_mean_brier=round(sum(ref_briers) / len(ref_briers), 6) if ref_briers else None,
        )

    worst_5 = sorted(results, key=lambda x: x.baseline_log_score)[:5]

    report = EvalReport(
        predictions_path=str(predictions_path),
        dataset_path=str(dataset_path),
        evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
        total_evaluated=len(results),
        missing_questions=missing_qids,
        overall_mean_log_score=round(sum(r.log_score for r in results) / len(results), 6),
        overall_mean_baseline_log_score=round(
            sum(r.baseline_log_score for r in results) / len(results), 6
        ),
        overall_mean_brier_or_rps=round(sum(r.brier_or_rps for r in results) / len(results), 6),
        by_type=by_type,
        worst_5=worst_5,
        per_question=results,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "score_report.json").write_text(
            report.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (output_dir / "score_report.md").write_text(
            render_markdown_report(report),
            encoding="utf-8",
        )

    return report


def render_markdown_report(report: EvalReport) -> str:
    """Render a human-readable Markdown evaluation report."""
    lines: list[str] = [
        "# Metaculus FutureEval 离线评测报告",
        "",
        f"- **Predictions**: `{report.predictions_path}`",
        f"- **Dataset**: `{report.dataset_path}`",
        f"- **Evaluated**: `{report.total_evaluated}` 题（缺失: `{len(report.missing_questions)}`）",
        f"- **Evaluated At (UTC)**: `{report.evaluated_at_utc}`",
        "",
        "## 1. 总分与分题型均分",
        "",
        "> 说明：`Log Score` 为自然对数评分（越大越好）；`Baseline Log Score` 为相对均匀先验的对数似然比（`0` = 均匀先验，正值优于均匀、负值劣于均匀，四类题型同尺度可比）；`Brier / RPS` 越小越好。",
        "",
        f"- **总平均 Log Score**: `{report.overall_mean_log_score:+.4f}`",
        f"- **总平均 Baseline Log Score (vs Uniform)**: `{report.overall_mean_baseline_log_score:+.4f}`",
        f"- **总平均 Brier / RPS**: `{report.overall_mean_brier_or_rps:.4f}`",
        "",
        "| 题型 | 题数 | Mean Log Score | Mean Baseline Log | Mean Brier/RPS | Bot Ref Log Score | Bot Ref Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for q_type, stats in report.by_type.items():
        ref_l = f"{stats.ref_mean_log_score:+.4f}" if stats.ref_mean_log_score is not None else "-"
        ref_b = f"{stats.ref_mean_brier:.4f}" if stats.ref_mean_brier is not None else "-"
        lines.append(
            f"| `{q_type}` | {stats.count} | {stats.mean_log_score:+.4f} | "
            f"{stats.mean_baseline_log_score:+.4f} | {stats.mean_brier_or_rps:.4f} | {ref_l} | {ref_b} |"
        )

    lines.extend(
        [
            "",
            "## 2. 最差 5 道扣分题定位与复盘",
            "",
            "| 排名 | Post ID | 题型 | 真实结算 | Baseline Log | Log Score | 问题定位 | 复盘说明 |",
            "| ---: | ---: | --- | --- | ---: | ---: | --- | --- |",
        ]
    )
    for rank, item in enumerate(report.worst_5, 1):
        lines.append(
            f"| {rank} | #{item.post_id} | `{item.question_type}` | `{item.resolution}` | "
            f"{item.baseline_log_score:+.4f} | {item.log_score:+.4f} | **{item.diagnosis_category}** | {item.diagnosis_detail} |"
        )

    lines.extend(
        [
            "",
            "## 3. 全 20 题与 `bot_aggregate_reference` 中心值对比表",
            "",
            "| Post ID | 题型 | 题目 | 真实结算 | 我方预测 | Bot Ref 中心值 | Log Score | Baseline Log | Brier/RPS | ΔLog vs Ref |",
            "| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in report.per_question:
        short_title = item.title[:48] + ("..." if len(item.title) > 48 else "")
        delta_s = f"{item.delta_vs_ref_log_score:+.3f}" if item.delta_vs_ref_log_score is not None else "-"
        lines.append(
            f"| #{item.post_id} | `{item.question_type}` | {short_title} | `{item.resolution}` | "
            f"{item.our_summary} | {item.bot_ref_summary} | {item.log_score:+.4f} | "
            f"{item.baseline_log_score:+.4f} | {item.brier_or_rps:.4f} | {delta_s} |"
        )

    lines.append("")
    return "\n".join(lines)


def print_eval_summary(report: EvalReport, output_dir: Optional[Path] = None) -> None:
    print("\n================ Stage 2 Offline Evaluation ================")
    print(f"Predictions          : {report.predictions_path}")
    print(f"Evaluated            : {report.total_evaluated} questions (missing={len(report.missing_questions)})")
    print(f"Overall Log Score    : {report.overall_mean_log_score:+.4f}")
    print(f"Overall Baseline Log : {report.overall_mean_baseline_log_score:+.4f} (vs uniform=0)")
    print(f"Overall Brier / RPS  : {report.overall_mean_brier_or_rps:.4f}")
    print("By Type:")
    for q_type, stats in report.by_type.items():
        ref_part = (
            f" | ref_log={stats.ref_mean_log_score:+.4f}"
            if stats.ref_mean_log_score is not None
            else ""
        )
        print(
            f"  - {q_type:15s} (n={stats.count}): log={stats.mean_log_score:+.4f} "
            f"| base_log={stats.mean_baseline_log_score:+.4f} | brier/rps={stats.mean_brier_or_rps:.4f}{ref_part}"
        )
    print("Worst 5 Penalty Questions:")
    for rank, item in enumerate(report.worst_5, 1):
        print(
            f"  {rank}. #{item.post_id} [{item.question_type}] res={item.resolution!r} "
            f"base_log={item.baseline_log_score:+.4f} | [{item.diagnosis_category}] {item.diagnosis_detail}"
        )
    if output_dir is not None:
        print(f"Saved Reports        : {output_dir / 'score_report.json'} & {output_dir / 'score_report.md'}")
    print("============================================================\n")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate any predictions.jsonl run against the 20-question benchmark."
    )
    parser.add_argument(
        "--predictions-path",
        type=Path,
        required=True,
        help="Path to predictions.jsonl from any Stage 1 / Stage 2 / Stage 3 run.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the ground-truth benchmark JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_STAGE2_OUTPUT_DIR,
        help="Directory to save score_report.json and score_report.md.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_CACHE_DIR,
        help="Directory containing cached evidence bundles for retrieval-gap diagnosis.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if not args.predictions_path.exists():
        print(f"Predictions file not found: {args.predictions_path}", file=sys.stderr)
        return 2
    report = evaluate_predictions(
        predictions_path=args.predictions_path,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        evidence_dir=args.evidence_dir,
    )
    print_eval_summary(report, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
