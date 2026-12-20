import numpy as np
import pytest

from forecastbt import metrics


def test_mae_simple():
    assert metrics.mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)


def test_smape_zero_zero_is_zero_and_bounded():
    assert metrics.smape([0, 0], [0, 0]) == 0.0
    assert metrics.smape([0], [5]) == pytest.approx(200.0)
    assert metrics.smape([10], [10]) == 0.0


def test_mase_scale_is_seasonal_naive_mae():
    h = np.array([1, 2, 3, 4, 5, 6, 7, 3, 2, 3, 4, 5, 6, 7], float)
    # |3-1| + 0*6 = 2 over 7 differences
    assert metrics.mase_scale(h) == pytest.approx(2 / 7)


def test_mase_scale_fallbacks():
    assert metrics.mase_scale(np.ones(20)) == 1.0          # flat: no error to scale by
    assert metrics.mase_scale(np.array([1.0, 3.0])) == 2.0  # too short: lag-1 naive


def test_mase_equals_one_for_seasonal_naive_quality():
    h = np.tile([1.0, 2, 3, 4, 5, 6, 7], 3) + np.r_[np.zeros(14), np.full(7, 1.0)]
    scale = metrics.mase_scale(h)
    assert metrics.mase([2.0], [2.0 + scale], h) == pytest.approx(1.0)


def test_bootstrap_ci_contains_mean():
    v = np.random.default_rng(0).normal(5, 1, 200)
    mean, lo, hi = metrics.bootstrap_mean_ci(v, n_boot=500)
    assert lo < mean < hi
    mean2, lo2, hi2 = metrics.bootstrap_grouped_mean_ci(v, np.repeat(np.arange(20), 10), n_boot=500)
    assert mean2 == pytest.approx(mean) and lo2 < mean2 < hi2
