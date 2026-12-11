"""Detection-first irregularity handling for ``irregular="tolerate"``.

Default ``analyze_growth`` remains strict. This module only runs when the
caller opts into tolerate mode. Detectors run before model competition:

1. Mild noise — rolling median (no cumulative-max) + decline budget.
2. Regime / step — single best break; prefer last segment or ``regime_shift``.
3. Seasonality — periodogram period; deseasonalize or ``seasonal_structure``.

Conflict policy: if both step and seasonality fire, prefer the step /
last-segment path only when the step score is strictly larger than the
seasonal score; otherwise refuse with ``seasonal_structure`` (or
``excessive_irregularity`` when the decline budget is blown) rather than
stacking transforms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from ._fit import rolling_median

IrregularAction = Literal["fit", "indeterminate"]
IrregularRoute = Literal[
    "clean",
    "mild_noise",
    "last_regime",
    "deseasonalize",
    "regime_shift",
    "seasonal_structure",
    "excessive_irregularity",
]

# Tuned for short growth series (n ~ 8-40). Documented in README Failure modes.
_DEFAULT_MAX_DECLINE_FRACTION = 0.35
_DEFAULT_MAX_SINGLE_DIP = 0.25
# Jump / growth-rate change score on log-differences. Smooth S-curves do not
# produce a single large jump the way flat-then-growth steps do, so this
# stays quiet on ordinary logistic/exponential noise.
_STEP_SCORE_THRESHOLD = 6.0
# Fraction of non-DC periodogram power in the top peak, and how dominant
# that peak must be versus the runner-up.
_SEASONAL_SCORE_THRESHOLD = 0.28
_SEASONAL_DOMINANCE = 1.8
_MIN_SEASONAL_PERIOD = 2


@dataclass(frozen=True)
class IrregularityReport:
    """Structured record of what tolerate-mode detection decided."""

    irregular: Literal["tolerate"]
    route: IrregularRoute
    action: IrregularAction
    indeterminate_reason: str | None
    decline_fraction: float
    max_relative_dip: float
    step_score: float
    step_index: int | None
    seasonal_score: float
    seasonal_period: int | None
    start_index: int
    smoothing_window: int
    transform_log: tuple[str, ...]


@dataclass(frozen=True)
class IrregularPreparation:
    """Prepared series plus the irregularity report for ``analyze_growth``."""

    time: np.ndarray
    values: np.ndarray
    report: IrregularityReport
    require_nondecreasing: bool


def resolve_irregular_inputs(
    time: npt.ArrayLike,
    values: npt.ArrayLike,
    *,
    min_points: int,
    min_relative_range: float,
    smoothing_window: int = 3,
    max_decline_fraction: float = _DEFAULT_MAX_DECLINE_FRACTION,
    max_single_dip: float = _DEFAULT_MAX_SINGLE_DIP,
) -> IrregularPreparation:
    """Detect irregular structure and return the series to analyze."""

    time_arr = np.asarray(time, dtype=float)
    value_arr = np.asarray(values, dtype=float)
    _validate_basic_shape(time_arr, value_arr, min_points=min_points)

    transform_log: list[str] = []
    denoised = rolling_median(value_arr, window=smoothing_window)
    if not np.allclose(denoised, value_arr):
        transform_log.append(
            f"Pre-fit rolling-median denoise (window={smoothing_window}); "
            "soft monotone path does not apply cumulative max."
        )
    working = np.clip(denoised, np.finfo(float).tiny, None)

    decline_fraction, max_relative_dip = _decline_metrics(working)
    step_index, step_score = _best_step_break(working, min_points=min_points)
    seasonal_period, seasonal_score = _best_seasonal_period(working)

    step_fires = step_score >= _STEP_SCORE_THRESHOLD and step_index is not None
    seasonal_fires = (
        seasonal_score >= _SEASONAL_SCORE_THRESHOLD and seasonal_period is not None
    )
    # Prefer step only when the jump score is decisive (2x threshold).
    # Otherwise seasonal wins the conflict rather than stacking transforms.
    prefer_step = step_fires and (
        not seasonal_fires or step_score >= 2.0 * _STEP_SCORE_THRESHOLD
    )

    # Decline budget check — may still be overridden by a clear regime split
    # that we can subset away from.
    decline_excess = (
        decline_fraction > max_decline_fraction or max_relative_dip > max_single_dip
    )

    if prefer_step:
        assert step_index is not None
        start = step_index
        if len(working) - start >= min_points:
            segment_vals = working[start:]
            segment_time = time_arr[start:]
            seg_decline, seg_dip = _decline_metrics(segment_vals)
            if (
                seg_decline <= max_decline_fraction
                and seg_dip <= max_single_dip
                and _has_growth(segment_vals, min_relative_range)
            ):
                transform_log.append(
                    f"Detected regime break near index {start} "
                    f"(step_score={step_score:.2f}); analyzing post-break window only."
                )
                report = IrregularityReport(
                    irregular="tolerate",
                    route="last_regime",
                    action="fit",
                    indeterminate_reason=None,
                    decline_fraction=seg_decline,
                    max_relative_dip=seg_dip,
                    step_score=step_score,
                    step_index=start,
                    seasonal_score=seasonal_score,
                    seasonal_period=seasonal_period,
                    start_index=start,
                    smoothing_window=smoothing_window,
                    transform_log=tuple(transform_log),
                )
                return IrregularPreparation(
                    time=segment_time,
                    values=segment_vals,
                    report=report,
                    require_nondecreasing=False,
                )
        transform_log.append(
            f"Detected regime break near index {start} "
            f"(step_score={step_score:.2f}); post-break window too short or "
            "still too irregular for a single-regime verdict."
        )
        report = IrregularityReport(
            irregular="tolerate",
            route="regime_shift",
            action="indeterminate",
            indeterminate_reason="regime_shift",
            decline_fraction=decline_fraction,
            max_relative_dip=max_relative_dip,
            step_score=step_score,
            step_index=start,
            seasonal_score=seasonal_score,
            seasonal_period=seasonal_period,
            start_index=0,
            smoothing_window=smoothing_window,
            transform_log=tuple(transform_log),
        )
        return IrregularPreparation(
            time=time_arr,
            values=working,
            report=report,
            require_nondecreasing=False,
        )

    if seasonal_fires:
        assert seasonal_period is not None
        if len(working) >= 2 * seasonal_period and _period_is_stable(
            working, seasonal_period
        ):
            adjusted = _deseasonalize_multiplicative(working, seasonal_period)
            adjusted = np.clip(adjusted, np.finfo(float).tiny, None)
            transform_log.append(
                f"Detected seasonal period={seasonal_period} "
                f"(seasonal_score={seasonal_score:.2f}); applied multiplicative "
                "seasonal adjustment before fitting."
            )
            des_decline, des_dip = _decline_metrics(adjusted)
            if des_decline > max_decline_fraction or des_dip > max_single_dip:
                transform_log.append(
                    "Seasonally adjusted series still exceeds the decline budget."
                )
                report = IrregularityReport(
                    irregular="tolerate",
                    route="excessive_irregularity",
                    action="indeterminate",
                    indeterminate_reason="excessive_irregularity",
                    decline_fraction=des_decline,
                    max_relative_dip=des_dip,
                    step_score=step_score,
                    step_index=step_index,
                    seasonal_score=seasonal_score,
                    seasonal_period=seasonal_period,
                    start_index=0,
                    smoothing_window=smoothing_window,
                    transform_log=tuple(transform_log),
                )
                return IrregularPreparation(
                    time=time_arr,
                    values=adjusted,
                    report=report,
                    require_nondecreasing=False,
                )
            report = IrregularityReport(
                irregular="tolerate",
                route="deseasonalize",
                action="fit",
                indeterminate_reason=None,
                decline_fraction=des_decline,
                max_relative_dip=des_dip,
                step_score=step_score,
                step_index=step_index,
                seasonal_score=seasonal_score,
                seasonal_period=seasonal_period,
                start_index=0,
                smoothing_window=smoothing_window,
                transform_log=tuple(transform_log),
            )
            return IrregularPreparation(
                time=time_arr,
                values=adjusted,
                report=report,
                require_nondecreasing=False,
            )
        transform_log.append(
            f"Strong seasonal energy detected (score={seasonal_score:.2f}) but "
            f"period is ambiguous or series too short for safe deseasonalizing."
        )
        report = IrregularityReport(
            irregular="tolerate",
            route="seasonal_structure",
            action="indeterminate",
            indeterminate_reason="seasonal_structure",
            decline_fraction=decline_fraction,
            max_relative_dip=max_relative_dip,
            step_score=step_score,
            step_index=step_index,
            seasonal_score=seasonal_score,
            seasonal_period=seasonal_period,
            start_index=0,
            smoothing_window=smoothing_window,
            transform_log=tuple(transform_log),
        )
        return IrregularPreparation(
            time=time_arr,
            values=working,
            report=report,
            require_nondecreasing=False,
        )

    if decline_excess or not _has_growth(working, min_relative_range):
        transform_log.append(
            f"Decline budget exceeded "
            f"(decline_fraction={decline_fraction:.2f}, "
            f"max_relative_dip={max_relative_dip:.2f}) or growth signal too weak."
        )
        report = IrregularityReport(
            irregular="tolerate",
            route="excessive_irregularity",
            action="indeterminate",
            indeterminate_reason="excessive_irregularity",
            decline_fraction=decline_fraction,
            max_relative_dip=max_relative_dip,
            step_score=step_score,
            step_index=step_index,
            seasonal_score=seasonal_score,
            seasonal_period=seasonal_period,
            start_index=0,
            smoothing_window=smoothing_window,
            transform_log=tuple(transform_log),
        )
        return IrregularPreparation(
            time=time_arr,
            values=working,
            report=report,
            require_nondecreasing=False,
        )

    route: IrregularRoute = "mild_noise" if transform_log else "clean"
    if route == "mild_noise":
        # transform_log already has the denoise note
        pass
    report = IrregularityReport(
        irregular="tolerate",
        route=route,
        action="fit",
        indeterminate_reason=None,
        decline_fraction=decline_fraction,
        max_relative_dip=max_relative_dip,
        step_score=step_score,
        step_index=step_index,
        seasonal_score=seasonal_score,
        seasonal_period=seasonal_period,
        start_index=0,
        smoothing_window=smoothing_window,
        transform_log=tuple(transform_log),
    )
    return IrregularPreparation(
        time=time_arr,
        values=working,
        report=report,
        require_nondecreasing=False,
    )


def _validate_basic_shape(
    time_arr: np.ndarray, value_arr: np.ndarray, *, min_points: int
) -> None:
    if time_arr.ndim != 1 or value_arr.ndim != 1:
        raise ValueError("time and values must be one-dimensional sequences")
    if len(time_arr) != len(value_arr):
        raise ValueError("time and values must have the same length")
    if len(time_arr) < min_points:
        raise ValueError(f"at least {min_points} observations are required")
    if not np.all(np.isfinite(time_arr)) or not np.all(np.isfinite(value_arr)):
        raise ValueError("time and values must contain only finite numbers")
    if np.any(np.diff(time_arr) <= 0.0):
        raise ValueError("time must be strictly increasing")
    if np.any(value_arr <= 0.0):
        raise ValueError("values must be strictly positive")


def _decline_metrics(values: np.ndarray) -> tuple[float, float]:
    diffs = np.diff(values)
    downs = np.maximum(-diffs, 0.0)
    observed_range = float(np.max(values) - np.min(values))
    if observed_range <= 0.0:
        decline_fraction = float(np.sum(downs))
    else:
        decline_fraction = float(np.sum(downs) / observed_range)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(values[:-1] > 0.0, downs / values[:-1], 0.0)
    max_relative_dip = float(np.max(rel)) if len(rel) else 0.0
    return decline_fraction, max_relative_dip


def _has_growth(values: np.ndarray, min_relative_range: float) -> bool:
    if min_relative_range <= 0.0:
        return True
    max_value = float(np.max(values))
    if max_value <= 0.0:
        return False
    observed_range = max_value - float(np.min(values))
    return (observed_range / max_value) >= min_relative_range


def _best_step_break(
    values: np.ndarray, *, min_points: int
) -> tuple[int | None, float]:
    """Best regime break from log-diff jump + left/right growth-rate change.

    Smooth curved growth (logistic) raises Chow-style linear-break scores even
    without a true step. Scoring a boundary jump relative to the MAD of
    log-differences, plus a change in mean growth rate, catches flat-then-
    growth while staying quiet on ordinary S-curves.
    """

    n = len(values)
    if n < 2 * min_points:
        return None, 0.0
    dlog = np.diff(np.log(values))
    med = float(np.median(dlog))
    mad = float(np.median(np.abs(dlog - med))) + 1e-12
    scale = 1.4826 * mad

    best_idx = None
    best_score = 0.0
    # Candidate break index i means the new regime starts at observation i
    # (so the jump into it is dlog[i-1]).
    for i in range(min_points, n - min_points + 1):
        jump = abs(float(dlog[i - 1]) - med) / scale
        left = dlog[: i - 1]
        right = dlog[i:]
        if len(left) == 0 or len(right) == 0:
            continue
        rate_change = abs(float(np.mean(right)) - float(np.mean(left))) / scale
        # Favor flat-then-growth: small left growth, larger right growth.
        left_abs = abs(float(np.mean(left))) / scale
        flat_then_growth = max(0.0, rate_change - left_abs)
        score = jump + rate_change + flat_then_growth
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx, float(best_score)


def _best_seasonal_period(values: np.ndarray) -> tuple[int | None, float]:
    """Return (period, score) from a normalized periodogram peak on detrended log y."""

    n = len(values)
    if n < 2 * _MIN_SEASONAL_PERIOD + 2:
        return None, 0.0
    log_y = np.log(values)
    # Linear detrend in index space.
    idx = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(idx, log_y, 1)
    detrended = log_y - (intercept + slope * idx)
    spectrum = np.abs(np.fft.rfft(detrended - np.mean(detrended))) ** 2
    if len(spectrum) < 3:
        return None, 0.0
    # Skip the DC component; search periods in [2, n//3].
    freqs = np.fft.rfftfreq(n)
    total = float(np.sum(spectrum[1:])) + 1e-12
    candidates: list[tuple[float, int]] = []
    for k in range(1, len(spectrum)):
        if freqs[k] <= 0.0:
            continue
        period = round(1.0 / freqs[k])
        if period < _MIN_SEASONAL_PERIOD or period > n // 3:
            continue
        score = float(spectrum[k] / total)
        candidates.append((score, period))
    if not candidates:
        return None, 0.0
    candidates.sort(reverse=True)
    best_score, best_period = candidates[0]
    second = candidates[1][0] if len(candidates) > 1 else 0.0
    if second > 0.0 and best_score < _SEASONAL_DOMINANCE * second:
        return None, float(best_score)
    return best_period, float(best_score)


def _period_is_stable(values: np.ndarray, period: int) -> bool:
    """Require at least two full cycles and a finite positive seasonal index."""

    if period < _MIN_SEASONAL_PERIOD or len(values) < 2 * period:
        return False
    try:
        adjusted = _deseasonalize_multiplicative(values, period)
    except ValueError:
        return False
    return bool(np.all(np.isfinite(adjusted)) and np.all(adjusted > 0.0))


def _deseasonalize_multiplicative(values: np.ndarray, period: int) -> np.ndarray:
    n = len(values)
    if period < _MIN_SEASONAL_PERIOD or n < 2 * period:
        raise ValueError("series too short for seasonal period")
    idx = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(idx, values, 1)
    trend = intercept + slope * idx
    trend = np.clip(trend, np.finfo(float).tiny, None)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ratio = values / trend
    if not np.all(np.isfinite(ratio)):
        raise ValueError("seasonal ratios are non-finite")
    seasonal = np.empty(period, dtype=float)
    for s in range(period):
        bucket = ratio[s::period]
        seasonal[s] = float(np.mean(bucket)) if len(bucket) else 1.0
    seasonal = np.clip(seasonal, np.finfo(float).tiny, None)
    mean_seasonal = float(np.mean(seasonal))
    if not np.isfinite(mean_seasonal) or mean_seasonal <= 0.0:
        raise ValueError("seasonal index mean is non-finite")
    seasonal /= mean_seasonal
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        adjusted = values / seasonal[np.arange(n) % period]
    if not np.all(np.isfinite(adjusted)) or np.any(adjusted <= 0.0):
        raise ValueError("deseasonalized series is non-finite or non-positive")
    return adjusted
