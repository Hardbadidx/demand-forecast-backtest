import copy

import numpy as np
import pytest

from forecastbt.backtest import make_window, origins_for, paired_difference, run_backtest, summarise
from forecastbt.data import make_panel
from forecastbt.models import GradientBoosting, HoltWinters, Naive, SeasonalNaive


def test_origins_end_on_the_last_day():
    assert origins_for(730, 14, 8, 14) == [604, 618, 632, 646, 660, 674, 688, 702, 716][1:]
    assert origins_for(100, 7, 3, 7) == [79, 86, 93]
    with pytest.raises(ValueError):
        origins_for(30, 14, 3, 14)


def test_window_hides_future_sales_but_shows_planned_promos():
    p = make_panel(1, 100, seed=1)
    w = make_window(p, 80, 10)
    assert w.sales.shape == (5, 80) and w.promo.shape == (5, 90) and len(w.dates) == 90


@pytest.mark.parametrize("model", [Naive(), SeasonalNaive(), HoltWinters(), GradientBoosting(max_iter=40)],
                         ids=lambda m: m.name)
def test_no_leakage_future_sales_do_not_change_forecasts(model):
    p = make_panel(1, 240, seed=4)
    q = copy.deepcopy(p)
    for s in q:
        s.sales[200:] = 999.0  # scramble everything from the origin on
    a = model.forecast(make_window(p, 200, 14))
    b = model.forecast(make_window(q, 200, 14))
    assert np.array_equal(a, b)


def test_run_backtest_records_and_summary():
    p = make_panel(1, 200, seed=2)
    models = [Naive(), SeasonalNaive(), HoltWinters()]
    res = run_backtest(p, models, horizon=7, n_origins=3, step=7, keep_forecasts=True)
    assert len(res["records"]) == 3 * len(p) * 3
    assert len(res["forecasts"]) == 9
    s = summarise(res["records"], [m.name for m in models], n_boot=100)
    assert set(s["overall"]) == {"naive", "seasonal_naive", "holt_winters"}
    assert sum(s["wins"].values()) == pytest.approx(1.0)
    assert len(s["by_horizon"]["naive"]) == 7
    lo, hi = s["overall"]["holt_winters"]["mase_ci"]
    assert lo <= s["overall"]["holt_winters"]["mase"] <= hi
    d = paired_difference(res["records"], "holt_winters", "naive", n_boot=100)
    assert d["ci"][0] <= d["mean_diff"] <= d["ci"][1]


def test_perfect_forecaster_scores_zero():
    class Oracle:
        name = "oracle"

        def __init__(self, panel):
            self.panel = panel

        def forecast(self, w):
            return np.vstack([s.sales[w.origin:w.origin + w.horizon] for s in self.panel])

    p = make_panel(1, 120, seed=3)
    res = run_backtest(p, [Oracle(p)], horizon=7, n_origins=2, step=7)
    assert all(r["mae"] == 0 and r["mase"] == 0 and r["smape"] == 0 for r in res["records"])
