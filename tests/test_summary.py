import numpy as np

from growthshape import analyze_growth


def _exp_series(a=4.0, r=0.16, n=15, start=0.0, stop=10.0):
    time = np.linspace(start, stop, n)
    values = a * np.exp(r * (time - time[0]))
    return time, values


def _logistic_series(k=120.0, r=0.7, t0=6.0, n=18, start=0.0, stop=12.0):
    time = np.linspace(start, stop, n)
    values = k / (1.0 + np.exp(-r * (time - t0)))
    return time, values


def test_summary_for_clear_exponential_says_accelerating():
    time, values = _exp_series(a=4.0, r=0.16, n=15)

    result = analyze_growth(time, values, n_boot=0)
    summary = result.summary()

    assert summary.startswith("Verdict:")
    assert "accelerating" in summary
    assert "exponential" in summary
    assert "Estimated ceiling" not in summary
    assert "Per-capita slope" in summary


def test_summary_for_clean_linear_says_steady():
    time = np.linspace(0.0, 10.0, 16)
    values = 5.0 + 2.0 * time

    result = analyze_growth(time, values, n_boot=0)
    summary = result.summary()

    assert summary.startswith("Verdict:")
    assert "steady" in summary
    assert "linear" in summary
    assert "Estimated ceiling" not in summary
    assert "forecast log-MAE median (linear)" in summary


def test_summary_for_clear_logistic_includes_K_and_inflection_intervals():
    time, values = _logistic_series(k=100.0, r=0.75, t0=5.0, n=22)

    result = analyze_growth(time, values, n_boot=200, bootstrap_seed=0)
    summary = result.summary()

    assert "leveling off" in summary
    assert "logistic" in summary
    assert "Estimated ceiling K" in summary
    assert "Estimated inflection time" in summary
    # The estimated ceiling should bracket (or match to solver precision) the true K.
    intervals = result.logistic_intervals
    assert intervals is not None
    assert intervals.K.low <= 100.0 * (1.0 + 1e-6)
    assert intervals.K.high >= 100.0 * (1.0 - 1e-6)


def test_summary_for_early_logistic_marks_indeterminate_with_reason():
    time, values = _logistic_series(k=200.0, r=0.35, t0=12.0, n=10, start=0.0, stop=5.0)

    result = analyze_growth(time, values, n_boot=100, bootstrap_seed=0)
    summary = result.summary()

    assert "indeterminate" in summary
    assert "logistic_unidentifiable" in summary
    assert "carrying capacity is not identified" in summary


def test_summary_for_polynomial_marks_power_law_shape_and_omits_K():
    # Post-T-27: polynomial growth has its own indeterminate reason rather
    # than falling through to neither_model_fits.
    time = np.linspace(1.0, 12.0, 16)
    values = time ** 3

    result = analyze_growth(time, values, n_boot=0)
    summary = result.summary()

    assert "indeterminate" in summary
    assert "power_law_shape" in summary
    assert "power-law shape" in summary
    # The underlying logistic fit is untrustworthy here, so K must not be
    # advertised in the summary even if the bootstrap had run.
    assert "Estimated ceiling" not in summary


def test_repr_returns_summary():
    time, values = _exp_series()

    result = analyze_growth(time, values, n_boot=0)

    assert repr(result) == result.summary()
