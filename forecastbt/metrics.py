"""Forecast error measures.

All three take actuals and forecasts for one forecast window (one series, one origin).

- MAE   mean absolute error, in units sold. Easy to read, but not comparable across
        products that sell 1 a day and 80 a day.
- MASE  MAE divided by the in-sample MAE of a seasonal-naive forecast (same weekday last
        week) on the training history (Hyndman & Koehler, 2006). Below 1 means better than
        that simple rule did in-sample; it is scale-free, so it can be averaged across products.
- sMAPE symmetric mean absolute percentage error, 0-200%. Defined as 0 on days where both
        actual and forecast are 0. It is unstable for slow movers, which is why it is
        reported next to MASE rather than alone.
"""
from __future__ import annotations

import numpy as np


def mae(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.mean(np.abs(a - f)))


def mase_scale(history, m: int = 7) -> float:
    """In-sample MAE of the seasonal-naive rule y[t] = y[t-m]. Falls back to the lag-1
    naive rule, then to 1.0, if the history is too short or perfectly flat."""
    h = np.asarray(history, float)
    if len(h) > m:
        s = float(np.mean(np.abs(h[m:] - h[:-m])))
        if s > 0:
            return s
    if len(h) > 1:
        s = float(np.mean(np.abs(np.diff(h))))
        if s > 0:
            return s
    return 1.0


def mase(actual, forecast, history, m: int = 7) -> float:
    return mae(actual, forecast) / mase_scale(history, m)


def smape(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    denom = np.abs(a) + np.abs(f)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(denom == 0, 0.0, 200.0 * np.abs(a - f) / denom)
    return float(np.mean(terms))


def bootstrap_mean_ci(values, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile bootstrap interval for the mean of `values`."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(v.mean()), float(lo), float(hi)


def bootstrap_grouped_mean_ci(values, groups, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """Bootstrap interval that resamples whole groups (e.g. series), because windows from
    the same series are not independent."""
    v = np.asarray(values, float)
    g = np.asarray(groups)
    keys = np.unique(g)
    sums = np.array([v[g == k].sum() for k in keys])
    counts = np.array([(g == k).sum() for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(v.mean()), float(lo), float(hi)
