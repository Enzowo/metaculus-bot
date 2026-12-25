"""CDF construction, standardization, and validation compatible with forecasting-tools.

Key invariants enforced by `_standardize_cdf`:
1. Exact dynamic length `target_len` (from `scaling.continuous_range`, or
   `(inbound_outcome_count or 200) + 1`).
2. All values finite and in [0.0, 1.0].
3. Strictly monotonically non-decreasing (with minimum positive step >= 5e-5 so
   slope never collapses to zero anywhere, including boundaries).
4. Adjacent bin probability mass (PMF) <= 0.20 (internally capped at 0.199 to
   keep floating-point rounding safely below 0.20).
5. Boundary tail handling according to `open_lower_bound` and `open_upper_bound`:
   - open lower bound -> cdf[0] >= 0.001; closed lower bound -> cdf[0] == 0.0
   - open upper bound -> cdf[-1] <= 0.999; closed upper bound -> cdf[-1] == 1.0
6. Fallback repair and warning logs for NaN, Inf, wrong length, percentage scale,
   out-of-range, or collapsed inputs.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterable, Optional, Sequence

from src.schemas import CDF_MAX_STEP, DEFAULT_CDF_LENGTH, ScalingSpec

logger = logging.getLogger(__name__)

DEFAULT_MIN_STEP = 5e-5
SAFE_MIN_STEP = 5.5e-5
SAFE_MAX_STEP = 0.199
DEFAULT_OPEN_TAIL = 0.001


def resolve_target_cdf_length(
    question: Any = None,
    *,
    scaling: Optional[ScalingSpec] = None,
    inbound_outcome_count: Optional[int] = None,
) -> int:
    """Resolve dynamic CDF length from question metadata.

    Priority:
    1. `len(question["scaling"]["continuous_range"])` if present (>= 2 points).
    2. `(question.get("inbound_outcome_count") or scaling.inbound_outcome_count or 200) + 1`.
    """
    cr: Optional[Sequence[Any]] = None
    ioc: Optional[int] = inbound_outcome_count

    if question is not None:
        if isinstance(question, dict):
            q_scaling = question.get("scaling") or {}
            if isinstance(q_scaling, dict):
                cr = q_scaling.get("continuous_range")
                if ioc is None:
                    ioc = question.get("inbound_outcome_count") or q_scaling.get(
                        "inbound_outcome_count"
                    )
            else:
                cr = getattr(q_scaling, "continuous_range", None)
                if ioc is None:
                    ioc = question.get("inbound_outcome_count") or getattr(
                        q_scaling, "inbound_outcome_count", None
                    )
        else:
            q_scaling = getattr(question, "scaling", None)
            if q_scaling is not None:
                cr = getattr(q_scaling, "continuous_range", None)
            if ioc is None:
                ioc = getattr(question, "inbound_outcome_count", None)
            if ioc is None and q_scaling is not None:
                ioc = getattr(q_scaling, "inbound_outcome_count", None)

    if cr is None and scaling is not None:
        cr = scaling.continuous_range
    if ioc is None and scaling is not None:
        ioc = scaling.inbound_outcome_count

    if cr is not None and len(cr) >= 2:
        return len(cr)
    return (int(ioc) if ioc else 200) + 1


def _uniform_cdf(
    length: int,
    open_lower_bound: bool,
    open_upper_bound: bool,
    open_tail: float = DEFAULT_OPEN_TAIL,
) -> list[float]:
    lo = open_tail if open_lower_bound else 0.0
    hi = (1.0 - open_tail) if open_upper_bound else 1.0
    if length <= 1:
        return [lo]
    step = (hi - lo) / (length - 1)
    out = [lo + i * step for i in range(length)]
    out[0] = lo
    out[-1] = hi
    return out


def _resample_linear(values: Sequence[float], target_len: int) -> list[float]:
    """Resample a sequence onto `target_len` evenly spaced indices."""
    n = len(values)
    if n == target_len:
        return list(values)
    if n == 0:
        return [i / max(target_len - 1, 1) for i in range(target_len)]
    if n == 1:
        return [values[0]] * target_len

    out: list[float] = []
    scale = (n - 1) / (target_len - 1)
    for i in range(target_len):
        pos = i * scale
        left = int(math.floor(pos))
        right = min(left + 1, n - 1)
        frac = pos - left
        out.append(values[left] * (1.0 - frac) + values[right] * frac)
    return out


def _repair_non_finite(values: list[Optional[float]]) -> tuple[list[float], bool]:
    """Interpolate missing / NaN / Inf entries from finite neighbors."""
    finite_indices = [
        i for i, v in enumerate(values) if v is not None and math.isfinite(v)
    ]
    if len(finite_indices) == len(values):
        return [float(v) for v in values], False  # type: ignore[arg-type]

    if len(finite_indices) < 2:
        # Cannot meaningfully interpolate; return linear ramp as fallback.
        n = len(values)
        return [i / max(n - 1, 1) for i in range(n)], True

    repaired = [0.0] * len(values)
    first_idx = finite_indices[0]
    last_idx = finite_indices[-1]
    for i in range(first_idx):
        repaired[i] = float(values[first_idx])  # type: ignore[arg-type]
    for i in range(last_idx + 1, len(values)):
        repaired[i] = float(values[last_idx])  # type: ignore[arg-type]

    for seg_idx in range(len(finite_indices) - 1):
        a = finite_indices[seg_idx]
        b = finite_indices[seg_idx + 1]
        va = float(values[a])  # type: ignore[arg-type]
        vb = float(values[b])  # type: ignore[arg-type]
        span = b - a
        for i in range(a, b + 1):
            frac = (i - a) / span
            repaired[i] = va * (1.0 - frac) + vb * frac
    return repaired, True


def _diffuse_excess_steps(steps: list[float], cap: float, passes: int = 80) -> list[float]:
    """Locally diffuse step mass exceeding `cap` to neighboring bins."""
    arr = list(steps)
    n = len(arr)
    if n <= 1:
        return arr

    for _ in range(passes):
        max_excess = 0.0
        next_arr = list(arr)
        for i, val in enumerate(arr):
            if val > cap:
                excess = val - cap
                if excess > max_excess:
                    max_excess = excess
                next_arr[i] -= excess
                if i == 0:
                    next_arr[1] += excess
                elif i == n - 1:
                    next_arr[n - 2] += excess
                else:
                    next_arr[i - 1] += 0.5 * excess
                    next_arr[i + 1] += 0.5 * excess
        arr = next_arr
        if max_excess < 1e-10:
            break
    return arr


def _project_steps_box_simplex(
    steps: list[float],
    target_sum: float,
    min_step: float,
    max_step: float,
) -> list[float]:
    """Euclidean projection of `steps` onto {d : min_step <= d_i <= max_step, sum(d) = target_sum}."""
    n = len(steps)
    if n == 0:
        return []

    min_possible = n * min_step
    max_possible = n * max_step
    if target_sum <= min_possible:
        return [min_step] * n
    if target_sum >= max_possible:
        return [max_step] * n

    # Find lambda such that sum(clip(steps[i] + lam, min_step, max_step)) == target_sum.
    lo_lam = min_step - max(steps) - 1.0
    hi_lam = max_step - min(steps) + 1.0

    for _ in range(80):
        mid = 0.5 * (lo_lam + hi_lam)
        total = 0.0
        for s in steps:
            v = s + mid
            if v < min_step:
                v = min_step
            elif v > max_step:
                v = max_step
            total += v
        if total < target_sum:
            lo_lam = mid
        else:
            hi_lam = mid

    lam = 0.5 * (lo_lam + hi_lam)
    projected = [min(max(s + lam, min_step), max_step) for s in steps]
    return projected


def _standardize_cdf(
    cdf: Iterable[float],
    open_lower_bound: bool = True,
    open_upper_bound: bool = True,
    *,
    target_len: Optional[int] = None,
    max_step: float = CDF_MAX_STEP,
    min_step: float = DEFAULT_MIN_STEP,
    open_tail: float = DEFAULT_OPEN_TAIL,
    warnings_out: Optional[list[str]] = None,
) -> list[float]:
    """Standardize any raw CDF sequence into a valid `target_len`-point Metaculus CDF.

    Compatible with `forecasting-tools` CDF validation rules for arbitrary
    numeric and discrete `target_len`.
    """

    def _warn(msg: str) -> None:
        logger.warning("CDF standardization: %s", msg)
        if warnings_out is not None:
            warnings_out.append(msg)

    if target_len is not None and target_len < 2:
        raise ValueError(f"target_len must be >= 2, got {target_len}")

    raw_list: list[Optional[float]] = []
    try:
        for item in cdf:
            try:
                val = float(item)
                raw_list.append(val)
            except (TypeError, ValueError):
                raw_list.append(math.nan)
    except TypeError:
        _warn("Input CDF was not iterable; falling back to uniform CDF.")
        return _uniform_cdf(
            target_len if target_len is not None else DEFAULT_CDF_LENGTH,
            open_lower_bound,
            open_upper_bound,
            open_tail,
        )

    resolved_len = (
        target_len
        if target_len is not None
        else (len(raw_list) if len(raw_list) >= 2 else DEFAULT_CDF_LENGTH)
    )

    if len(raw_list) == 0:
        _warn("Empty CDF input; falling back to uniform CDF.")
        return _uniform_cdf(resolved_len, open_lower_bound, open_upper_bound, open_tail)

    repaired, had_non_finite = _repair_non_finite(raw_list)
    if had_non_finite:
        _warn("CDF contained NaN/Inf or non-numeric entries; repaired via interpolation/fallback.")

    if len(repaired) != resolved_len:
        _warn(f"CDF length was {len(repaired)} (expected {resolved_len}); resampled linearly.")
        repaired = _resample_linear(repaired, resolved_len)

    # Detect percentage scale (e.g. [0..100]) vs out-of-range values.
    v_min = min(repaired)
    v_max = max(repaired)
    if v_max > 1.5 and v_max <= 100.0 and v_min >= -1e-6:
        _warn(f"CDF appears to be in percentage scale (max={v_max:.3f}); dividing by 100.")
        repaired = [v / 100.0 for v in repaired]
        v_min = min(repaired)
        v_max = max(repaired)
    elif v_max > 100.0 or v_min < -1.0:
        _warn(
            f"CDF values severely out of [0, 1] scale (min={v_min:.3f}, max={v_max:.3f}); "
            "min-max rescaling or falling back to uniform."
        )
        if v_max - v_min > 1e-12:
            repaired = [(v - v_min) / (v_max - v_min) for v in repaired]
        else:
            repaired = _uniform_cdf(resolved_len, open_lower_bound, open_upper_bound, open_tail)
    elif v_min < 0.0 or v_max > 1.0:
        _warn(f"CDF had values slightly outside [0, 1] (min={v_min:.4f}, max={v_max:.4f}); clipped.")

    repaired = [min(max(v, 0.0), 1.0) for v in repaired]

    # Enforce monotonic non-decreasing.
    non_monotonic = False
    for i in range(1, resolved_len):
        if repaired[i] < repaired[i - 1]:
            non_monotonic = True
            repaired[i] = repaired[i - 1]
    if non_monotonic:
        _warn("CDF had decreasing segments; enforced monotonicity.")

    num_bins = resolved_len - 1
    eff_min_step = max(min_step, SAFE_MIN_STEP) if min_step > 0 else 0.0
    if num_bins * eff_min_step >= 0.5:
        eff_min_step = min_step
    eff_max_step = min(max_step - 1e-3, SAFE_MAX_STEP) if max_step > 0.01 else max_step * 0.99
    min_total_span = num_bins * eff_min_step

    # Determine target lower/upper boundary values respecting open/closed bounds.
    if open_lower_bound:
        max_lo = (1.0 - open_tail if open_upper_bound else 1.0) - min_total_span
        lo = min(max(repaired[0], open_tail), max_lo)
    else:
        lo = 0.0

    if open_upper_bound:
        min_hi = lo + min_total_span
        hi = max(min(repaired[-1], 1.0 - open_tail), min_hi)
    else:
        hi = 1.0

    # Affine-align raw interior shape into [lo, hi] if collapsed or shifted.
    raw_span = repaired[-1] - repaired[0]
    target_span = hi - lo
    if num_bins * eff_max_step < target_span and num_bins * max_step >= target_span:
        eff_max_step = max_step
    if raw_span < 1e-9:
        _warn("CDF collapsed to near-constant value; blending toward uniform shape.")
        aligned = [lo + (i / num_bins) * target_span for i in range(resolved_len)]
    else:
        aligned = [
            lo + ((v - repaired[0]) / raw_span) * target_span
            for v in repaired
        ]

    steps = [aligned[i + 1] - aligned[i] for i in range(num_bins)]
    if any(s > max_step for s in steps):
        _warn(
            f"CDF max single-bin increment {max(steps):.4f} exceeded {max_step:.2f}; "
            "diffusing excess mass."
        )
        steps = _diffuse_excess_steps(steps, cap=eff_max_step)

    steps = _project_steps_box_simplex(
        steps,
        target_sum=target_span,
        min_step=eff_min_step,
        max_step=eff_max_step,
    )

    out = [lo]
    acc = lo
    for s in steps:
        acc += s
        out.append(acc)
    out[0] = lo
    out[-1] = hi
    return out


def validate_cdf(
    cdf: Sequence[float],
    open_lower_bound: Optional[bool] = None,
    open_upper_bound: Optional[bool] = None,
    *,
    expected_len: Optional[int] = None,
    max_step: float = CDF_MAX_STEP,
    min_step: float = DEFAULT_MIN_STEP,
    open_tail: float = DEFAULT_OPEN_TAIL,
) -> tuple[bool, list[str]]:
    """Validate a CDF against Metaculus / forecasting-tools constraints."""
    errors: list[str] = []
    if len(cdf) < 2:
        errors.append(f"Expected CDF length >= 2, got {len(cdf)}")
        return False, errors
    if expected_len is not None and len(cdf) != expected_len:
        errors.append(f"Expected length {expected_len}, got {len(cdf)}")
        return False, errors

    for i, val in enumerate(cdf):
        if not math.isfinite(val):
            errors.append(f"Non-finite value at index {i}: {val}")
        elif val < -1e-12 or val > 1.0 + 1e-12:
            errors.append(f"Value out of [0, 1] at index {i}: {val}")
        if i > 0:
            diff = val - cdf[i - 1]
            if diff < -1e-12:
                errors.append(f"Non-monotonic at index {i}: {cdf[i - 1]} -> {val}")
            elif diff < min_step - 1e-9:
                errors.append(f"Step below min_step ({min_step}) at index {i}: {diff:.8f}")
            if diff > max_step + 1e-9:
                errors.append(f"Step exceeds max_step ({max_step}) at index {i}: {diff:.8f}")

    if open_lower_bound is True and cdf[0] < open_tail - 1e-9:
        errors.append(f"Open lower bound requires cdf[0] >= {open_tail}, got {cdf[0]:.6f}")
    if open_lower_bound is False and abs(cdf[0] - 0.0) > 1e-9:
        errors.append(f"Closed lower bound requires cdf[0] == 0.0, got {cdf[0]:.6f}")

    if open_upper_bound is True and cdf[-1] > (1.0 - open_tail) + 1e-9:
        errors.append(f"Open upper bound requires cdf[-1] <= {1.0 - open_tail}, got {cdf[-1]:.6f}")
    if open_upper_bound is False and abs(cdf[-1] - 1.0) > 1e-9:
        errors.append(f"Closed upper bound requires cdf[-1] == 1.0, got {cdf[-1]:.6f}")

    return len(errors) == 0, errors


def build_continuous_grid(scaling: ScalingSpec, cdf_size: Optional[int] = None) -> list[float]:
    """Build the x-value grid of length `cdf_size` for a numeric/discrete question.

    Uses `scaling.continuous_range` verbatim when available and matching `cdf_size`.
    """
    resolved_size = cdf_size if cdf_size is not None else resolve_target_cdf_length(scaling=scaling)
    if scaling.continuous_range and len(scaling.continuous_range) == resolved_size:
        return [float(x) for x in scaling.continuous_range]

    r_min = scaling.range_min if scaling.range_min is not None else scaling.nominal_min
    r_max = scaling.range_max if scaling.range_max is not None else scaling.nominal_max
    if r_min is None or r_max is None or r_max <= r_min:
        return [i / max(resolved_size - 1, 1) for i in range(resolved_size)]

    # Support Metaculus log scaling when zero_point is specified.
    zp = scaling.zero_point
    if zp is not None and (r_min - zp) > 0 and (r_max - zp) > 0:
        ratio = (r_max - zp) / (r_min - zp)
        return [
            zp + (r_min - zp) * (ratio ** (i / (resolved_size - 1)))
            for i in range(resolved_size)
        ]

    span = r_max - r_min
    return [r_min + span * (i / (resolved_size - 1)) for i in range(resolved_size)]


def quantiles_to_cdf(
    quantiles: dict[float, float],
    scaling: ScalingSpec,
    *,
    open_lower_bound: Optional[bool] = None,
    open_upper_bound: Optional[bool] = None,
    cdf_size: Optional[int] = None,
    target_len: Optional[int] = None,
) -> tuple[list[float], list[str]]:
    """Convert predicted {percentile: x_value} pairs into a standardized CDF on `continuous_range`."""
    warnings: list[str] = []
    open_lo = scaling.open_lower_bound if open_lower_bound is None else open_lower_bound
    open_hi = scaling.open_upper_bound if open_upper_bound is None else open_upper_bound
    resolved_len = (
        target_len
        if target_len is not None
        else (cdf_size if cdf_size is not None else resolve_target_cdf_length(scaling=scaling))
    )

    grid = build_continuous_grid(scaling, cdf_size=resolved_len)
    x_min, x_max = grid[0], grid[-1]
    domain_span = max(x_max - x_min, 1e-9)

    # Filter and normalize quantile keys to probabilities in (0, 1).
    clean_pairs: list[tuple[float, float]] = []
    for k, v in quantiles.items():
        try:
            p = float(k)
            xv = float(v)
        except (TypeError, ValueError):
            warnings.append(f"Ignored non-numeric quantile entry ({k!r}: {v!r}).")
            continue
        if not (math.isfinite(p) and math.isfinite(xv)):
            warnings.append(f"Ignored non-finite quantile entry ({k!r}: {v!r}).")
            continue
        if p > 1.0 and p <= 100.0:
            p = p / 100.0
        if 0.0 < p < 1.0:
            clean_pairs.append((p, xv))

    if len(clean_pairs) < 2:
        warnings.append("Fewer than 2 valid quantiles provided; falling back to uniform CDF.")
        return _standardize_cdf(
            _uniform_cdf(resolved_len, open_lo, open_hi),
            open_lower_bound=open_lo,
            open_upper_bound=open_hi,
            target_len=resolved_len,
            warnings_out=warnings,
        ), warnings

    # Sort by percentile and enforce non-decreasing x values.
    clean_pairs.sort(key=lambda item: item[0])
    ps = [p for p, _ in clean_pairs]
    xs = [x for _, x in clean_pairs]
    if any(xs[i] < xs[i - 1] for i in range(1, len(xs))):
        warnings.append("Predicted quantiles were out of order; sorted x values monotonically.")
        xs = sorted(xs)

    # Guard against severe scale mismatch (all quantiles completely outside domain).
    if xs[-1] < x_min or xs[0] > x_max:
        warnings.append(
            f"All predicted quantiles [{xs[0]:.4g}, {xs[-1]:.4g}] fell outside question range "
            f"[{x_min:.4g}, {x_max:.4g}]; blending with weakly informative fallback."
        )
        fallback = _uniform_cdf(resolved_len, open_lo, open_hi)
        return _standardize_cdf(
            fallback,
            open_lower_bound=open_lo,
            open_upper_bound=open_hi,
            target_len=resolved_len,
            warnings_out=warnings,
        ), warnings

    # Build piecewise anchor points (x_anchor, p_anchor) with sensible tail anchors.
    # For flat identical quantiles, add tiny spread so interpolation stays well-defined.
    eps = domain_span * 1e-6
    dedup_x: list[float] = []
    dedup_p: list[float] = []
    for x, p in zip(xs, ps):
        if dedup_x and x <= dedup_x[-1]:
            x = dedup_x[-1] + eps
        dedup_x.append(x)
        dedup_p.append(p)

    # Estimate tail scale from IQR / outer spread.
    spread = max(dedup_x[-1] - dedup_x[0], domain_span * 0.05)

    anchor_x: list[float] = []
    anchor_p: list[float] = []

    if open_lo:
        low_x = min(x_min, dedup_x[0] - 0.5 * spread)
        if low_x >= dedup_x[0]:
            low_x = dedup_x[0] - 0.25 * spread
        low_p = max(DEFAULT_OPEN_TAIL, min(dedup_p[0] * 0.25, 0.05))
        anchor_x.append(low_x)
        anchor_p.append(low_p)
    else:
        anchor_x.append(min(x_min, dedup_x[0] - eps))
        anchor_p.append(0.0)

    for x, p in zip(dedup_x, dedup_p):
        if x > anchor_x[-1]:
            anchor_x.append(x)
            anchor_p.append(max(p, anchor_p[-1]))

    if open_hi:
        high_x = max(x_max, dedup_x[-1] + 0.5 * spread)
        if high_x <= anchor_x[-1]:
            high_x = anchor_x[-1] + 0.25 * spread
        high_p = min(1.0 - DEFAULT_OPEN_TAIL, max(1.0 - (1.0 - dedup_p[-1]) * 0.25, 0.95))
        anchor_x.append(high_x)
        anchor_p.append(max(high_p, anchor_p[-1]))
    else:
        anchor_x.append(max(x_max, anchor_x[-1] + eps))
        anchor_p.append(1.0)

    # Evaluate piecewise linear CDF on the exact `continuous_range` x-grid.
    raw_cdf: list[float] = []
    seg = 0
    last_seg = len(anchor_x) - 2
    for gx in grid:
        if gx <= anchor_x[0]:
            raw_cdf.append(anchor_p[0])
            continue
        if gx >= anchor_x[-1]:
            raw_cdf.append(anchor_p[-1])
            continue
        while seg < last_seg and gx > anchor_x[seg + 1]:
            seg += 1
        x0, x1 = anchor_x[seg], anchor_x[seg + 1]
        p0, p1 = anchor_p[seg], anchor_p[seg + 1]
        frac = (gx - x0) / max(x1 - x0, 1e-12)
        raw_cdf.append(p0 + frac * (p1 - p0))

    std_cdf = _standardize_cdf(
        raw_cdf,
        open_lower_bound=open_lo,
        open_upper_bound=open_hi,
        target_len=resolved_len,
        warnings_out=warnings,
    )
    return std_cdf, warnings


def resample_cdf_for_metaculus(
    cdf_201: Sequence[float],
    inbound_outcome_count: Optional[int],
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> list[float]:
    """Ensure a CDF matches `inbound_outcome_count + 1` points for discrete Metaculus submission."""
    target_len = (int(inbound_outcome_count) if inbound_outcome_count else 200) + 1
    if len(cdf_201) == target_len:
        ok, _ = validate_cdf(
            cdf_201,
            open_lower_bound=open_lower_bound,
            open_upper_bound=open_upper_bound,
            expected_len=target_len,
        )
        if ok:
            return list(cdf_201)
    resampled = _resample_linear(cdf_201, target_len)
    return _standardize_cdf(
        resampled,
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
        target_len=target_len,
    )
