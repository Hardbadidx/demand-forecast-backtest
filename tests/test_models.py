import datetime as dt

import numpy as np
import pytest

from forecastbt.backtest import make_window
from forecastbt.data import Series, make_panel
from forecastbt.models import GradientBoosting, HoltWinters, Naive, SeasonalNaive


def series_from(values, promo=None, sid="s"):
    n = len(values)
    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    promo = np.zeros(n, int) if promo is None else np.asarray(promo)
    return Series(sid, "test", dates, np.asarray(values, float), promo, np.ones(n), np.zeros(n, int))


def test_naive_repeats_last_value():
    w = make_window([series_from(np.arange(30))], 20, 5)
    assert Naive().forecast(w).tolist() == [[19.0] * 5]


def test_seasonal_naive_repeats_last_week():
    w = make_window([series_from(np.arange(40))], 21, 10)
    assert SeasonalNaive().forecast(w)[0].tolist() == [14, 15, 16, 17, 18, 19, 20, 14, 15, 16]


def test_holt_winters_learns_a_weekly_pattern():
    pattern = np.array([10, 12, 15, 20, 30, 40, 25], float)
    y = np.tile(pattern, 30)
    w = make_window([series_from(y)], 196, 14)
    fc = HoltWinters().forecast(w)[0]
    assert np.max(np.abs(fc - np.tile(pattern, 2))) < 0.5


def test_holt_winters_follows_a_trend():
    y = 50 + 0.5 * np.arange(300) + np.tile([0, 2, 4, 6, 4, 2, 0], 43)[:300]
    w = make_window([series_from(y)], 280, 14)
    fc = HoltWinters().forecast(w)[0]
    truth = y[280:294]
    snaive = SeasonalNaive().forecast(w)[0]
    assert fc[-1] > fc[0]  # still rising
    assert np.mean(np.abs(fc - truth)) < np.mean(np.abs(snaive - truth))


def test_holt_winters_short_history_falls_back():
    s = series_from(np.r_[np.arange(10), np.zeros(5)])
    w = make_window([s], 10, 3)
    fc = HoltWinters().forecast(w)[0]
    assert fc.shape == (3,) and np.all(fc == pytest.approx(np.mean(np.arange(3, 10))))


@pytest.fixture(scope="module")
def small_panel():
    return make_panel(n_per_kind=2, n_days=260, seed=7)


def test_gbm_shapes_and_non_negative(small_panel):
    w = make_window(small_panel, 240, 7)
    fc = GradientBoosting(max_iter=60).forecast(w)
    assert fc.shape == (len(small_panel), 7) and (fc >= 0).all()


def test_gbm_uses_planned_promotions():
    rng = np.random.default_rng(0)
    n = 300
    panel = []
    for i in range(6):
        promo = (rng.random(n) < 0.2).astype(int)
        y = rng.poisson(20 * np.where(promo == 1, 2.5, 1.0)).astype(float)
        panel.append(series_from(y, promo, sid=f"p{i}"))
    for s in panel:  # force a promotion on day 3 of the horizon, none on day 2
        s.promo[281], s.promo[282] = 0, 1
    w = make_window(panel, 280, 7)
    fc = GradientBoosting(max_iter=80).forecast(w)
    assert (fc[:, 2] > 1.5 * fc[:, 1]).all()


def test_gbm_falls_back_with_too_little_history():
    s = series_from(np.arange(30) % 7 + 5.0)
    w = make_window([s], 20, 7)
    assert GradientBoosting().forecast(w).tolist() == SeasonalNaive().forecast(w).tolist()
