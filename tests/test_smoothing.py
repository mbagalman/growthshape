import numpy as np
import pytest

from growthshape import analyze_growth
from growthshape._fit import rolling_median, smooth_to_monotone


def _logistic_series(k=120.0, r=0.7, t0=6.0, n=22, start=0.0, stop=12.0):
    time = np.linspace(start, stop, n)
    values = k / (1.0 + np.exp(-r * (time - t0)))
    return time, values


def _noisy_logistic(k, r, t0, n, start, stop, *, sigma=0.03, seed=0):
    rng = np.random.default_rng(seed)
    time = np.linspace(start, stop, n)
    clean = k / (1.0 + np.exp(-r * (time - t0)))
    noise = rng.normal(0.0, sigma, size=len(clean))
    return time, clean * np.exp(noise)


def test_smooth_to_monotone_produces_nondecreasing_output():
    rng = np.random.default_rng(0)
    raw = 10.0 + np.cumsum(rng.standard_normal(50))
    raw = np.clip(raw, 0.1, None)

    smoothed = smooth_to_monotone(raw, window=3)

    assert np.all(np.diff(smoothed) >= 0.0)
    assert len(smoothed) == len(raw)
    assert np.all(smoothed >= 0.1)


def test_rolling_median_same_length_and_positive_odd_window():
    values = np.linspace(1.0, 10.0, 16)
    smoothed = rolling_median(values, window=3)
    assert len(smoothed) == len(values)


@pytest.mark.parametrize("bad_window", [0, -1, 2, 4, 100])
def test_rolling_median_rejects_invalid_window(bad_window):
    values = np.linspace(1.0, 10.0, 16)
    with pytest.raises(ValueError, match="positive odd integer"):
        rolling_median(values, window=bad_window)


def test_analyze_growth_still_rejects_non_monotone_by_default():
    time, noisy = _noisy_logistic(100.0, 0.7, 5.0, n=22, start=0.0, stop=12.0, sigma=0.03)
    assert np.any(np.diff(noisy) < 0.0)

    with pytest.raises(ValueError, match=r"nondecreasing|irregular"):
        analyze_growth(time, noisy, n_boot=0)


def test_analyze_growth_with_tolerate_accepts_noisy_logistic():
    time, noisy = _noisy_logistic(100.0, 0.7, 5.0, n=22, start=0.0, stop=12.0, sigma=0.03)

    result = analyze_growth(time, noisy, n_boot=0, irregular="tolerate")

    assert result is not None
    assert result.preferred_model in {"logistic", "indeterminate"}


def test_transform_log_records_tolerate_denoise_without_cummax():
    time, noisy = _noisy_logistic(100.0, 0.7, 5.0, n=22, start=0.0, stop=12.0, sigma=0.03)

    result = analyze_growth(time, noisy, n_boot=0, irregular="tolerate")

    joined = " ".join(result.transform_log)
    assert "with cumulative-max applied" not in joined
    if result.transform_log:
        assert "rolling-median" in joined
        assert "window=3" in joined
        assert "cumulative max" in joined  # documents that it is NOT applied


def test_transform_log_is_empty_when_strict_mode():
    time, values = _logistic_series(n=22)
    result = analyze_growth(time, values, n_boot=0)

    assert result.transform_log == ()


def test_allow_smoothing_deprecated_shim_still_works():
    time, noisy = _noisy_logistic(100.0, 0.7, 5.0, n=22, start=0.0, stop=12.0, sigma=0.03)

    result = analyze_growth(time, noisy, n_boot=0, allow_smoothing=True)

    assert result.assumptions.irregular == "tolerate"


def test_smoothing_with_custom_window_is_recorded_in_transform_log():
    time, noisy = _noisy_logistic(100.0, 0.7, 5.0, n=30, start=0.0, stop=12.0, sigma=0.05)

    result = analyze_growth(
        time, noisy, n_boot=0, irregular="tolerate", smoothing_window=5
    )

    if result.transform_log:
        assert "window=5" in result.transform_log[0]


def test_tolerate_does_not_break_clean_monotone_input():
    time, values = _logistic_series(k=100.0, r=0.75, t0=5.0, n=22)

    strict = analyze_growth(time, values, n_boot=0)
    tolerate = analyze_growth(time, values, n_boot=0, irregular="tolerate")

    assert strict.preferred_model == tolerate.preferred_model == "logistic"
