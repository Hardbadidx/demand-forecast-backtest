"""Synthetic daily retail demand with a known structure.

Each series is one product in one store. Daily demand is

    level(t) x weekday pattern x yearly season x promotion lift x event lift

and the recorded sales are a draw from a gamma-Poisson (over-dispersed) distribution
around that demand. Promotions, prices and calendar events are *planned*, so they are
known for the forecast horizon too, as they would be in a real retailer.

Five kinds of series (the "segments" used in the reports):

- steady        a stable product with a weekday pattern and a mild yearly season
- trend         sales growing or shrinking steadily
- promo         frequent promotions with large lifts and price cuts
- intermittent  slow movers: under ~2 units a day, many zero days
- shift         a sudden, permanent change in level (a competitor opens, a listing change)
"""
from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass, field

import numpy as np

KINDS = ("steady", "trend", "promo", "intermittent", "shift")

# Calendar events: (month, day) -> (event id, demand multiplier)
EVENTS = {
    (1, 1): (1, 0.55),     # New Year's Day: many shops closed or quiet
    (2, 14): (2, 1.25),
    (11, 27): (3, 1.6),    # three-day autumn sale
    (11, 28): (3, 1.7),
    (11, 29): (3, 1.5),
    (12, 24): (4, 1.8),
    (12, 25): (5, 0.35),
    (12, 31): (6, 1.4),
}


@dataclass
class Series:
    series_id: str
    kind: str
    dates: list            # list of datetime.date
    sales: np.ndarray      # float array of daily units sold
    promo: np.ndarray      # 0/1 planned promotion
    price: np.ndarray      # planned shelf price
    event: np.ndarray      # calendar event id (0 = none)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.sales)


def calendar(start: dt.date, n_days: int):
    dates = [start + dt.timedelta(days=i) for i in range(n_days)]
    event = np.zeros(n_days, dtype=int)
    event_mult = np.ones(n_days)
    for i, d in enumerate(dates):
        if (d.month, d.day) in EVENTS:
            event[i], event_mult[i] = EVENTS[(d.month, d.day)]
    dow = np.array([d.weekday() for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates])
    return dates, dow, doy, event, event_mult


def promo_schedule(rng, n_days: int, rate_per_month: float, min_len=3, max_len=7):
    """Planned promotion days: short campaigns that start at random."""
    promo = np.zeros(n_days, dtype=int)
    t = int(rng.integers(5, 30))
    while t < n_days:
        length = int(rng.integers(min_len, max_len + 1))
        promo[t:t + length] = 1
        gap = rng.exponential(30.0 / max(rate_per_month, 1e-6))
        t += length + max(7, int(gap))
    return promo


def draw_sales(rng, demand: np.ndarray, dispersion: float) -> np.ndarray:
    """Gamma-Poisson draw: mean = demand, variance = demand + demand^2 / dispersion."""
    shape = dispersion
    lam = rng.gamma(shape, np.maximum(demand, 1e-9) / shape)
    return rng.poisson(lam).astype(float)


def make_series(series_id: str, kind: str, rng, start: dt.date, n_days: int) -> Series:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    dates, dow, doy, event, event_mult = calendar(start, n_days)
    t = np.arange(n_days)

    weekday_amp = rng.uniform(0.15, 0.45)
    peak_day = int(rng.integers(4, 7))            # Friday, Saturday or Sunday busiest
    weekday = 1 + weekday_amp * np.cos(2 * np.pi * (dow - peak_day) / 7)
    yearly_amp = rng.uniform(0.05, 0.2)
    yearly_phase = rng.uniform(0, 2 * np.pi)
    yearly = 1 + yearly_amp * np.sin(2 * np.pi * doy / 365.25 + yearly_phase)

    base_price = float(np.round(rng.uniform(1.5, 25), 2))
    promo_rate, lift_lo, lift_hi, disc = 0.8, 1.2, 1.5, 0.10
    level = np.full(n_days, rng.uniform(20, 80))
    dispersion = rng.uniform(8, 20)
    meta = {}

    if kind == "trend":
        growth = rng.choice([-1, 1]) * rng.uniform(0.25, 0.7)  # total change over the period
        level = level[0] * np.clip(1 + growth * t / n_days, 0.2, None)
        meta["growth"] = float(growth)
    elif kind == "promo":
        promo_rate, lift_lo, lift_hi, disc = 2.5, 1.6, 2.6, 0.25
    elif kind == "intermittent":
        level = np.full(n_days, rng.uniform(0.3, 1.8))
        dispersion = rng.uniform(1.0, 3.0)
        weekday = 1 + 0.5 * (weekday - 1)
    elif kind == "shift":
        at = int(rng.integers(int(n_days * 0.55), int(n_days * 0.97)))
        factor = float(rng.choice([rng.uniform(0.45, 0.7), rng.uniform(1.4, 1.9)]))
        level = np.where(t >= at, level * factor, level)
        meta["shift_day"], meta["shift_factor"] = at, factor

    promo = promo_schedule(rng, n_days, promo_rate)
    lift = rng.uniform(lift_lo, lift_hi)
    price = np.where(promo == 1, np.round(base_price * (1 - disc), 2), base_price)
    demand = level * weekday * yearly * np.where(promo == 1, lift, 1.0) * event_mult
    sales = draw_sales(rng, demand, dispersion)
    meta.update(promo_lift=float(lift), base_price=base_price)
    return Series(series_id, kind, dates, sales, promo, price.astype(float), event, meta)


def make_panel(n_per_kind: int = 8, n_days: int = 730, seed: int = 101,
               start: dt.date = dt.date(2024, 1, 1), kinds=KINDS) -> list[Series]:
    rng = np.random.default_rng(seed)
    panel = []
    for kind in kinds:
        for i in range(n_per_kind):
            panel.append(make_series(f"{kind}_{i:02d}", kind, rng, start, n_days))
    return panel


# ---------------------------------------------------------------- CSV in and out
COLUMNS = ["series_id", "kind", "date", "sales", "promo", "price", "event"]


def write_csv(panel: list[Series], path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for s in panel:
            for i, d in enumerate(s.dates):
                w.writerow([s.series_id, s.kind, d.isoformat(), int(s.sales[i]),
                            int(s.promo[i]), f"{s.price[i]:.2f}", int(s.event[i])])


def read_csv(path) -> list[Series]:
    """Read a long-format CSV (one row per series and day). `kind`, `promo`, `price`
    and `event` are optional; missing ones default to 'unknown', 0, 1.0 and 0."""
    rows: dict[str, list] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["series_id"], []).append(r)
    panel = []
    for sid, rs in rows.items():
        rs.sort(key=lambda r: r["date"])
        dates = [dt.date.fromisoformat(r["date"]) for r in rs]
        if any((b - a).days != 1 for a, b in zip(dates, dates[1:])):
            raise ValueError(f"series {sid}: dates must be consecutive days with no gaps")
        panel.append(Series(
            sid, rs[0].get("kind") or "unknown", dates,
            np.array([float(r["sales"]) for r in rs]),
            np.array([int(r.get("promo") or 0) for r in rs]),
            np.array([float(r.get("price") or 1.0) for r in rs]),
            np.array([int(r.get("event") or 0) for r in rs]),
        ))
    lengths = {len(s) for s in panel}
    if len(lengths) != 1:
        raise ValueError("all series must cover the same dates")
    return panel
