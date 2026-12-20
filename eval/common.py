"""Shared helpers for the evaluation scripts."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from forecastbt import config  # noqa: E402
from forecastbt.backtest import paired_difference, run_backtest, summarise  # noqa: E402
from forecastbt.models import all_models  # noqa: E402

EVAL = ROOT / "eval"


def evaluate(panel, gbm_params=None, n_boot=2000, keep_forecasts=True):
    models = all_models(**(gbm_params if gbm_params is not None else config.GBM_PARAMS))
    names = [m.name for m in models]
    res = run_backtest(panel, models, config.HORIZON, config.N_ORIGINS, config.STEP, keep_forecasts)
    summary = summarise(res["records"], names, n_boot)
    summary["paired"] = {
        "gbm_minus_holt_winters": paired_difference(res["records"], "gbm", "holt_winters", n_boot),
        "gbm_minus_seasonal_naive": paired_difference(res["records"], "gbm", "seasonal_naive", n_boot),
        "holt_winters_minus_seasonal_naive": paired_difference(res["records"], "holt_winters", "seasonal_naive", n_boot),
    }
    summary["n_series"] = len(panel)
    summary["origins"] = [panel[0].dates[o].isoformat() for o in res["origins"]]
    summary["kinds"] = {k: sum(1 for s in panel if s.kind == k) for k in sorted({s.kind for s in panel})}
    return res, summary, names


def rounded(obj, nd=4):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: rounded(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, nd) for v in obj]
    return obj


def save_json(obj, path):
    pathlib.Path(path).write_text(json.dumps(rounded(obj), indent=1) + "\n")


def forecasts_payload(panel, res, names, tail_days=160):
    """Compact forecasts + recent actuals for the browser demo."""
    n = len(panel[0])
    start = n - tail_days
    out = {"start_date": panel[0].dates[start].isoformat(), "origins": [o - start for o in res["origins"]],
           "horizon": res["horizon"], "models": names, "series": []}
    for i, s in enumerate(panel):
        out["series"].append({
            "id": s.series_id, "kind": s.kind,
            "actual": [int(v) for v in s.sales[start:]],
            "promo": [int(v) for v in s.promo[start:]],
            "fc": {m: [[round(float(v), 1) for v in res["forecasts"][(m, o)][i]] for o in res["origins"]] for m in names},
        })
    return out


def records_payload(res):
    keep = ("model", "series_id", "kind", "origin_date", "mae", "mase", "smape")
    return [{k: r[k] for k in keep} for r in res["records"]]
