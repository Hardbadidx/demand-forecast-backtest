"""The held-out panel. Written AFTER the model files were frozen (eval/FROZEN.txt).

It differs from dev in ways the models were never tuned on:

- a different random seed and a different time of year: 900 days from 1 March 2024, so
  the scored windows run from late April to mid-August 2026 (dev ends at Christmas);
- 30 series of the five dev kinds (6 each), freshly drawn;
- 20 series of five NEW kinds (4 each):
    new_product    zero sales until a launch 150-200 days before the end, then a 30-day ramp-up
    seasonal_peak  a strong summer season (+/-60-90% around the yearly mean)
    promo_dip      big promotions followed by a 5-day dip while shoppers use up their stock
    price_change   a permanent 15-30% price rise late in the series (demand falls with it)
    stockout       several 3-6 day runs of zero sales when the shelf is empty
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from forecastbt.data import KINDS, Series, calendar, draw_sales, make_series, promo_schedule

SEED = 202
START = dt.date(2024, 3, 1)
N_DAYS = 900
NEW_KINDS = ("new_product", "seasonal_peak", "promo_dip", "price_change", "stockout")


def _base(rng, n_days, dow):
    weekday_amp = rng.uniform(0.15, 0.45)
    peak_day = int(rng.integers(4, 7))
    weekday = 1 + weekday_amp * np.cos(2 * np.pi * (dow - peak_day) / 7)
    return weekday, rng.uniform(20, 80), float(np.round(rng.uniform(1.5, 25), 2)), rng.uniform(8, 20)


def make_new_series(series_id, kind, rng, start=START, n_days=N_DAYS) -> Series:
    dates, dow, doy, event, event_mult = calendar(start, n_days)
    t = np.arange(n_days)
    weekday, level0, base_price, dispersion = _base(rng, n_days, dow)
    yearly = 1 + rng.uniform(0.05, 0.2) * np.sin(2 * np.pi * doy / 365.25 + rng.uniform(0, 2 * np.pi))
    level = np.full(n_days, level0)
    promo = promo_schedule(rng, n_days, 0.8)
    lift = rng.uniform(1.2, 1.5)
    price = np.where(promo == 1, np.round(base_price * 0.9, 2), base_price).astype(float)
    extra = np.ones(n_days)
    meta = {}

    if kind == "new_product":
        launch = n_days - int(rng.integers(150, 201))
        ramp = np.clip((t - launch + 1) / 30.0, 0, 1)
        level = level * ramp
        promo[:launch] = 0
        meta["launch_day"] = launch
    elif kind == "seasonal_peak":
        amp = rng.uniform(0.6, 0.9)
        yearly = 1 + amp * np.cos(2 * np.pi * (doy - 196) / 365.25)   # peak mid-July
        meta["season_amp"] = float(amp)
    elif kind == "promo_dip":
        promo = promo_schedule(rng, n_days, 2.0)
        lift = rng.uniform(2.0, 3.0)
        price = np.where(promo == 1, np.round(base_price * 0.7, 2), base_price).astype(float)
        ends = np.where((promo[:-1] == 1) & (promo[1:] == 0))[0] + 1
        for e in ends:
            extra[e:e + 5] *= 0.6
    elif kind == "price_change":
        at = n_days - int(rng.integers(60, 200))
        rise = rng.uniform(0.15, 0.30)
        price = np.where(t >= at, price * (1 + rise), price)
        extra = np.where(t >= at, (1 + rise) ** -1.5, 1.0)
        meta["price_change_day"], meta["price_rise"] = at, float(rise)
    elif kind == "stockout":
        pass  # zeros applied after the draw
    else:
        raise ValueError(kind)

    demand = level * weekday * yearly * np.where(promo == 1, lift, 1.0) * event_mult * extra
    sales = draw_sales(rng, demand, dispersion)
    if kind == "stockout":
        n_out = int(rng.integers(6, 11))
        for _ in range(n_out):
            s0 = int(rng.integers(30, n_days - 3))
            sales[s0:s0 + int(rng.integers(3, 7))] = 0
        meta["stockouts"] = n_out
    return Series(series_id, kind, dates, sales, promo.astype(int), np.round(price, 2), event, meta)


def make_holdout_panel(n_old=6, n_new=4) -> list[Series]:
    rng = np.random.default_rng(SEED)
    panel = []
    for kind in KINDS:
        for i in range(n_old):
            panel.append(make_series(f"{kind}_h{i:02d}", kind, rng, START, N_DAYS))
    for kind in NEW_KINDS:
        for i in range(n_new):
            panel.append(make_new_series(f"{kind}_h{i:02d}", kind, rng))
    return panel
