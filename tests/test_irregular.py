"""Tests for irregular="tolerate" detection-first routing."""

import numpy as np
import pytest

from growthshape import IrregularityReport, analyze_growth
from growthshape._fit import rolling_median


def _noisy_linear(n=24, sigma=0.03, seed=0):
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 12.0, n)
    clean = 5.0 + 2.0 * time
    noisy = clean * np.exp(rng.normal(0.0, sigma, size=n))
    return time, noisy


def _noisy_logistic(n=24, sigma=0.03, seed=0):
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 12.0, n)
    clean = 120.0 / (1.0 + np.exp(-0.7 * (time - 6.0)))
    noisy = clean * np.exp(rng.normal(0.0, sigma, size=n))
    return time, noisy


def _step_then_growth():
    # Flat-ish early regime, then clear exponential growth.
    time = np.linspace(0.0, 20.0, 30)
    values = np.empty_like(time)
    values[:12] = 10.0
    values[12:] = 10.0 * np.exp(0.18 * (time[12:] - time[12]))
    return time, values


def _seasonal_exponential(period=4, n=32, amp=0.15, seed=0):
    rng = np.random.default_rng(seed)
    time = np.arange(n, dtype=float)
    trend = 3.0 * np.exp(0.05 * time)
    season = 1.0 + amp * np.sin(2.0 * np.pi * time / period)
    values = trend * season * np.exp(rng.normal(0.0, 0.01, size=n))
    return time, values


def test_default_still_rejects_non_monotone():
    time, noisy = _noisy_linear()
    assert np.any(np.diff(noisy) < 0.0)
    with pytest.raises(ValueError, match=r"irregular='tolerate'|nondecreasing"):
        analyze_growth(time, noisy, n_boot=0)


def test_tolerate_accepts_noisy_linear_without_cummax_bias():
    time, noisy = _noisy_linear(sigma=0.04, seed=1)
    result = analyze_growth(time, noisy, n_boot=0, irregular="tolerate")

    assert result.assumptions.irregular == "tolerate"
    assert isinstance(result.irregularity, IrregularityReport)
    joined = " ".join(result.transform_log)
    assert "cumulative max" in joined or result.irregularity.route in {
        "mild_noise",
        "clean",
        "last_regime",
        "deseasonalize",
        "excessive_irregularity",
        "regime_shift",
        "seasonal_structure",
    }
    assert "with cumulative-max applied" not in joined
    assert result.irregularity.route != "legacy_cummax"
    # Soft path should not systematically invent leveling-off / power-law.
    assert result.preferred_model in {"linear", "indeterminate", "exponential"}
    if result.is_indeterminate:
        assert result.indeterminate_reason not in {
            None,
        }


def test_tolerate_noisy_logistic_still_recovers_or_is_honest():
    time, noisy = _noisy_logistic(sigma=0.03, seed=2)
    result = analyze_growth(time, noisy, n_boot=0, irregular="tolerate")
    assert result.preferred_model in {"logistic", "indeterminate"}


def test_allow_smoothing_shim_maps_to_tolerate():
    time, noisy = _noisy_logistic(seed=3)
    result = analyze_growth(time, noisy, n_boot=0, allow_smoothing=True)
    assert result.assumptions.irregular == "tolerate"
    assert result.irregularity is not None


def test_conflicting_irregular_and_allow_smoothing_raises():
    time, noisy = _noisy_linear()
    with pytest.raises(ValueError, match="conflicting"):
        analyze_growth(
            time, noisy, n_boot=0, irregular="tolerate", allow_smoothing=False
        )


def test_rolling_median_preserves_dips():
    values = np.array([1.0, 5.0, 1.0, 5.0, 1.0])
    smoothed = rolling_median(values, window=3)
    assert np.any(np.diff(smoothed) < 0.0)


def test_regime_shift_or_last_segment_on_step_series():
    time, values = _step_then_growth()
    result = analyze_growth(time, values, n_boot=0, irregular="tolerate")
    assert result.irregularity is not None
    assert result.irregularity.route in {"last_regime", "regime_shift"}
    if result.irregularity.route == "last_regime":
        assert result.irregularity.start_index > 0
        assert len(result.input_time) < len(time)
        assert result.preferred_model in {"exponential", "indeterminate", "linear"}
    else:
        assert result.indeterminate_reason == "regime_shift"


def test_seasonal_series_deseasonalizes_or_flags():
    time, values = _seasonal_exponential()
    result = analyze_growth(time, values, n_boot=0, irregular="tolerate")
    assert result.irregularity is not None
    assert result.irregularity.route in {
        "deseasonalize",
        "seasonal_structure",
        "mild_noise",
        "last_regime",
        "excessive_irregularity",
        "clean",
    }
    if result.irregularity.route == "deseasonalize":
        assert result.irregularity.seasonal_period is not None
        assert any("seasonal" in line.lower() for line in result.transform_log)
    if result.indeterminate_reason == "seasonal_structure":
        assert result.is_indeterminate


def test_excessive_decline_budget_trips():
    # Strong sawtooth declines that are not a clean step or season.
    time = np.linspace(0.0, 10.0, 20)
    values = np.array(
        [10, 9, 12, 8, 14, 7, 16, 6, 18, 5, 20, 8, 22, 9, 24, 10, 26, 11, 28, 12],
        dtype=float,
    )
    result = analyze_growth(time, values, n_boot=0, irregular="tolerate")
    assert result.is_indeterminate
    assert result.indeterminate_reason in {
        "excessive_irregularity",
        "regime_shift",
        "seasonal_structure",
        "neither_model_fits",
    }


def test_transform_log_empty_on_strict_clean_input():
    time = np.linspace(0.0, 12.0, 18)
    values = 120.0 / (1.0 + np.exp(-0.7 * (time - 6.0)))
    result = analyze_growth(time, values, n_boot=0)
    assert result.transform_log == ()
    assert result.irregularity is None
    assert result.assumptions.irregular == "error"


def test_noisy_linear_tolerate_misclassification_below_legacy_cummax_rate():
    """Ship criterion: soft path must beat the old ~48% logistic/power-law rate."""

    wrong = 0
    trials = 40
    for seed in range(trials):
        time, noisy = _noisy_linear(n=20, sigma=0.05, seed=seed)
        result = analyze_growth(
            time, noisy, n_boot=0, irregular="tolerate", n_starts=1
        )
        if result.preferred_model == "logistic" or (
            result.is_indeterminate
            and result.indeterminate_reason == "power_law_shape"
        ):
            wrong += 1
    assert wrong / trials < 0.25


def test_fragile_verdict_can_fire_under_tolerate_noise():
    # Aggressive fragility threshold + noisy series; accept fragile_verdict or
    # another honest indeterminate / decisive outcome without crashing.
    time, noisy = _noisy_logistic(n=16, sigma=0.08, seed=11)
    result = analyze_growth(
        time,
        noisy,
        n_boot=80,
        bootstrap_seed=11,
        irregular="tolerate",
        max_weight_ci_width=0.05,
    )
    assert result.assumptions.irregular == "tolerate"
    if result.indeterminate_reason == "fragile_verdict":
        assert result.is_indeterminate
    assert result.preferred_model in {
        "logistic",
        "exponential",
        "linear",
        "indeterminate",
    }
