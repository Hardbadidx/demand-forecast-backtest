"""The recorded results must match the code: frozen files unchanged, dev numbers reproducible,
the held-out first run on file, and every headline number in the README read from those files."""
import json
import pathlib

import pytest

from common import EVAL, evaluate
from forecastbt.data import make_panel
from freeze import current_hashes, recorded_hashes

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_frozen_files_unchanged():
    assert recorded_hashes() == current_hashes()


def test_dev_results_reproduce_for_the_simple_models():
    recorded = json.loads((EVAL / "dev_results.json").read_text())
    from forecastbt import config
    from forecastbt.backtest import run_backtest, summarise
    from forecastbt.models import HoltWinters, Naive, SeasonalNaive

    models = [Naive(), SeasonalNaive(), HoltWinters()]
    res = run_backtest(make_panel(), models, config.HORIZON, config.N_ORIGINS, config.STEP)
    s = summarise(res["records"], [m.name for m in models], n_boot=50)
    for m in ("naive", "seasonal_naive", "holt_winters"):
        for k in ("mae", "mase", "smape"):
            assert s["overall"][m][k] == pytest.approx(recorded["overall"][m][k], abs=1e-4)


def test_holdout_first_run_is_recorded_once():
    rec = json.loads((EVAL / "holdout_first_run.json").read_text())
    assert rec["run_at"].startswith("2026-12-13")
    s = rec["summary"]
    assert s["n_series"] == 50 and s["overall"]["gbm"]["windows"] == 400
    assert set(s["by_kind"]["gbm"]) >= {"new_product", "seasonal_peak", "promo_dip", "price_change", "stockout"}


def _fmt(x, nd):
    return f"{x:.{nd}f}"


def test_readme_numbers_come_from_the_recorded_files():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    dev = json.loads((EVAL / "dev_results.json").read_text())
    hold = json.loads((EVAL / "holdout_first_run.json").read_text())["summary"]
    diag = json.loads((EVAL / "diagnostics.json").read_text())
    for s in (dev, hold):
        for m, o in s["overall"].items():
            row = f"| {_fmt(o['mae'], 2)} | {_fmt(o['mase'], 3)} ({_fmt(o['mase_ci'][0], 2)}–{_fmt(o['mase_ci'][1], 2)}) | {_fmt(o['smape'], 1)}% | {100 * s['wins'][m]:.1f}% |"
            assert row in readme, row
    ex = diag["holdout"]["excluding_new_product"]
    for m in ex:
        assert _fmt(ex[m]["mase"], 3) in readme
    for m, v in hold["by_kind"].items():
        for k in ("seasonal_peak", "stockout", "new_product", "promo"):
            assert _fmt(v[k], 2) in readme, (m, k)
    assert f"{100 * diag['holdout']['loses_to_seasonal_naive']['gbm']['share']:.1f}%" in readme
