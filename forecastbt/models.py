"""The four forecasters compared in the backtest.

Every model gets a `Window`: sales *before* the forecast origin only, plus the planned
promotions, prices and calendar events up to the end of the horizon. Because the backtest
builds the window by slicing, a model cannot see future sales even by mistake.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

SEASON = 7  # weekly season for daily retail data


@dataclass
class Window:
    """What a forecaster is allowed to see at one forecast origin."""
    series_ids: list
    kinds: list
    sales: np.ndarray        # (n_series, origin): history only
    promo: np.ndarray        # (n_series, origin + horizon): planned, known ahead
    price: np.ndarray        # (n_series, origin + horizon)
    event: np.ndarray        # (n_series, origin + horizon)
    dates: list              # origin + horizon dates
    horizon: int

    @property
    def origin(self) -> int:
        return self.sales.shape[1]


class Naive:
    """Tomorrow, and every day after, will sell what the last day sold."""
    name = "naive"
    label = "Naive (last value)"

    def forecast(self, w: Window) -> np.ndarray:
        last = w.sales[:, -1:]
        return np.repeat(last, w.horizon, axis=1).astype(float)


class SeasonalNaive:
    """Each day will sell what the same weekday sold last week."""
    name = "seasonal_naive"
    label = "Seasonal naive (same weekday last week)"

    def forecast(self, w: Window) -> np.ndarray:
        last_week = w.sales[:, -SEASON:]
        reps = int(np.ceil(w.horizon / SEASON))
        return np.tile(last_week, (1, reps))[:, :w.horizon].astype(float)


class HoltWinters:
    """Additive Holt-Winters exponential smoothing with a damped trend and a weekly season.

    Smoothing parameters are chosen per series, at each origin, by grid search on the
    one-step-ahead squared error over the last `fit_days` of history. The grid is
    evaluated for all parameter combinations at once (vectorised over the grid).
    """
    name = "holt_winters"
    label = "Exponential smoothing (Holt-Winters, damped)"

    def __init__(self, alphas=(0.05, 0.1, 0.2, 0.35, 0.5), betas=(0.0, 0.01, 0.05),
                 gammas=(0.05, 0.1, 0.2, 0.35), phi=0.9, fit_days=364):
        a, b, g = np.meshgrid(alphas, betas, gammas, indexing="ij")
        self.alpha, self.beta, self.gamma = a.ravel(), b.ravel(), g.ravel()
        self.phi = phi
        self.fit_days = fit_days

    def _fit_one(self, y: np.ndarray, horizon: int) -> np.ndarray:
        m = SEASON
        y = y[-self.fit_days:].astype(float)
        if len(y) < 2 * m:  # too short for a season: simple exponential smoothing on the mean
            return np.full(horizon, float(np.mean(y[-m:])))
        k = len(self.alpha)
        level = np.full(k, y[:m].mean())
        trend = np.zeros(k)
        season = np.tile(y[:m] - y[:m].mean(), (k, 1))       # (k, m)
        sse = np.zeros(k)
        a, b, g, phi = self.alpha, self.beta, self.gamma, self.phi
        for t in range(m, len(y)):
            s = season[:, t % m]
            pred = level + phi * trend + s
            err = y[t] - pred
            if t >= 2 * m:
                sse += err ** 2
            new_level = level + phi * trend + a * err
            trend = phi * trend + b * a * err
            season[:, t % m] = s + g * (1 - a) * err
            level = new_level
        best = int(np.argmin(sse))
        steps = np.arange(1, horizon + 1)
        damp = np.cumsum(phi ** steps)
        idx = (len(y) + steps - 1) % m
        fc = level[best] + damp * trend[best] + season[best, idx]
        return np.maximum(fc, 0.0)

    def forecast(self, w: Window) -> np.ndarray:
        return np.vstack([self._fit_one(y, w.horizon) for y in w.sales])


# ------------------------------------------------------------------ gradient boosting
LOOKBACK = 28


def _features(sales, promo, price, event, dates_doy, dows, c, horizon):
    """Feature rows for every series at origin c and every step h = 1..horizon.

    Sales features are divided by the series' recent mean (scale), so one global model can
    learn from slow and fast sellers together. Returns X (n*horizon, F) and scale (n,).
    """
    n = sales.shape[0]
    hist = sales[:, max(0, c - LOOKBACK):c]
    scale = np.maximum(hist.mean(axis=1), 0.1)
    last7 = sales[:, max(0, c - 7):c].mean(axis=1) / scale
    last1 = sales[:, c - 1] / scale
    promo_hist = promo[:, max(0, c - LOOKBACK):c].mean(axis=1)
    price_ref = np.maximum(price[:, max(0, c - LOOKBACK):c].mean(axis=1), 1e-6)
    rows = []
    for h in range(1, horizon + 1):
        t = c + h - 1
        # same weekday, last 4 weeks (only days that exist)
        lags = [t - 7 * k for k in range(1, 5)]
        lags = [l for l in lags if 0 <= l < c] or [c - 1]
        same_dow = sales[:, lags].mean(axis=1) / scale
        last_year = sales[:, t - 364] / scale if t - 364 >= 0 else np.full(n, np.nan)
        doy = dates_doy[t]
        rows.append(np.column_stack([
            np.full(n, h), np.full(n, dows[t]),
            np.full(n, np.sin(2 * np.pi * doy / 365.25)), np.full(n, np.cos(2 * np.pi * doy / 365.25)),
            promo[:, t], price[:, t] / price_ref, event[:, t],
            last7, last1, same_dow, last_year, promo_hist, np.log(scale),
        ]))
    X = np.stack(rows, axis=1).reshape(n * horizon, -1)   # row order: series-major
    return X, scale


FEATURE_NAMES = ["horizon", "weekday", "doy_sin", "doy_cos", "promo", "price_ratio", "event",
                 "last7_mean", "last_value", "same_weekday_4wk", "same_day_last_year",
                 "promo_share_28d", "log_scale"]


class GradientBoosting:
    """A single global gradient-boosted tree model for all series (direct multi-horizon).

    At each origin it is trained on many past origins (every `train_step` days) inside the
    history, with targets = sales / recent mean. It can use the planned promotions, prices
    and events, which the three simple methods ignore.
    """
    name = "gbm"
    label = "Gradient boosting (global, direct)"

    def __init__(self, loss="poisson", max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                 min_samples_leaf=40, train_step=7, min_history=56, random_state=0):
        self.params = dict(loss=loss, max_iter=max_iter, learning_rate=learning_rate,
                           max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
                           early_stopping=False, random_state=random_state)
        self.train_step = train_step
        self.min_history = min_history

    def forecast(self, w: Window) -> np.ndarray:
        from sklearn.ensemble import HistGradientBoostingRegressor

        H, c = w.horizon, w.origin
        doy = np.array([d.timetuple().tm_yday for d in w.dates])
        dows = np.array([d.weekday() for d in w.dates])
        sales = np.concatenate([w.sales, np.zeros((w.sales.shape[0], H))], axis=1)  # pad; never read past c

        X_parts, y_parts = [], []
        for c2 in range(c - H, self.min_history - 1, -self.train_step):
            X, scale = _features(sales, w.promo, w.price, w.event, doy, dows, c2, H)
            target = w.sales[:, c2:c2 + H] / scale[:, None]
            X_parts.append(X)
            y_parts.append(target.reshape(-1))
        if not X_parts:  # history too short to train: fall back to seasonal naive
            return SeasonalNaive().forecast(w)
        X_train = np.vstack(X_parts)
        empty = np.isnan(X_train).all(axis=0)  # e.g. "same day last year" with < 1 year of history
        X_train[:, empty] = 0.0                # a constant column is never split on
        model = HistGradientBoostingRegressor(**self.params)
        model.fit(X_train, np.concatenate(y_parts))
        Xf, scale = _features(sales, w.promo, w.price, w.event, doy, dows, c, H)
        Xf[:, empty] = 0.0
        pred = model.predict(Xf).reshape(-1, H) * scale[:, None]
        return np.maximum(pred, 0.0)


def all_models(**gbm_kwargs):
    return [Naive(), SeasonalNaive(), HoltWinters(), GradientBoosting(**gbm_kwargs)]
