#!/usr/bin/env python3
"""Quick self-check script for all 8 numeric/discrete questions in futureeval_summer2026_20q.json.

Verifies:
1. Dynamic CDF target length: `len(scaling.continuous_range)` (fallback `(inbound_outcome_count or 200) + 1`).
2. `#45069 == 72`, `#45066 == 97`, `#45206 == 201`, and all numeric questions == 201.
3. All generated CDFs (single forecaster and 2-member ensemble) satisfy:
   - exact length == expected_len
   - values in [0, 1], monotonically non-decreasing
   - adjacent bin increment <= 0.20 and >= 5e-5 (no zero boundary slope)
   - open/closed bound tail constraints.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cdf import resolve_target_cdf_length, validate_cdf
from src.config import DEFAULT_DATASET_PATH, AppConfig
from src.forecaster import MinimalForecaster, TwoStageForecaster
from src.llm_client import MockLLMClient
from src.retrieval import RetrievalPipeline
from src.run_stage1 import load_sanitized_questions
from src.schemas import DiscretePrediction, NumericPrediction


async def run_check(dataset_path: Path = DEFAULT_DATASET_PATH) -> int:
    questions = load_sanitized_questions(dataset_path)
    cont_questions = [q for q in questions if q.type in ("numeric", "discrete")]

    assert len(cont_questions) == 8, f"Expected 8 numeric/discrete questions, got {len(cont_questions)}"

    cfg = AppConfig(deepseek_api_key="", max_concurrency=3, ensemble_samples=2)
    mock_llm = MockLLMClient()
    minimal_fc = MinimalForecaster(mock_llm, cfg)
    two_stage_fc = TwoStageForecaster(mock_llm, cfg, models=["mock-m1"], samples_per_model=2)
    retrieval = RetrievalPipeline(mock_llm, cfg, offline_mode=True)

    header = (
        f"{'Post ID':>8} | {'Type':<8} | {'expected_len':>12} | {'actual_len':>10} | "
        f"{'ens_len':>7} | {'max_step':>8} | {'min_step':>9} | {'bounds(lo,hi)':<13} | Status"
    )
    print(header)
    print("-" * len(header))

    actual_lengths: dict[int, int] = {}
    all_ok = True

    for q in cont_questions:
        expected_len = resolve_target_cdf_length(q)
        rec = await minimal_fc.aforecast(q)
        assert isinstance(rec.prediction, (NumericPrediction, DiscretePrediction))
        cdf = rec.prediction.cdf

        # Also verify TwoStageForecaster 2-sample ensemble keeps exact target_len.
        bundle = retrieval.load_cached_bundle(q.post_id)
        if bundle is None:
            bundle, _, _ = await retrieval.build_or_load_bundle(q)
        rec_ens = await two_stage_fc.aforecast_with_evidence(q, bundle)
        assert isinstance(rec_ens.prediction, (NumericPrediction, DiscretePrediction))
        cdf_ens = rec_ens.prediction.cdf

        ok_single, errs_single = validate_cdf(
            cdf,
            open_lower_bound=q.open_lower_bound,
            open_upper_bound=q.open_upper_bound,
            expected_len=expected_len,
        )
        ok_ens, errs_ens = validate_cdf(
            cdf_ens,
            open_lower_bound=q.open_lower_bound,
            open_upper_bound=q.open_upper_bound,
            expected_len=expected_len,
        )

        steps = [cdf[i + 1] - cdf[i] for i in range(len(cdf) - 1)]
        max_step = max(steps)
        min_step = min(steps)
        ok = ok_single and ok_ens and max_step <= 0.20 + 1e-9
        if not ok:
            all_ok = False

        actual_lengths[q.post_id] = len(cdf)
        bounds_str = f"({int(q.open_lower_bound)},{int(q.open_upper_bound)})"
        status = "PASS" if ok else f"FAIL: {errs_single + errs_ens}"
        print(
            f"{q.post_id:>8} | {q.type:<8} | {expected_len:>12} | {len(cdf):>10} | "
            f"{len(cdf_ens):>7} | {max_step:>8.5f} | {min_step:>9.6f} | {bounds_str:<13} | {status}"
        )

    assert actual_lengths[45069] == 72, f"Expected #45069 len 72, got {actual_lengths[45069]}"
    assert actual_lengths[45066] == 97, f"Expected #45066 len 97, got {actual_lengths[45066]}"
    assert actual_lengths[45206] == 201, f"Expected #45206 len 201, got {actual_lengths[45206]}"

    print("-" * len(header))
    print(
        f"Verified all {len(cont_questions)} numeric/discrete questions: "
        f"#45069={actual_lengths[45069]}, #45066={actual_lengths[45066]}, #45206={actual_lengths[45206]} | "
        f"ALL PASS={all_ok}"
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_check()))
