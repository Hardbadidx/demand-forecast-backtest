"""Rolling-origin backtest (Tashman, 2000).

Pretend to stand at several past dates ("origins"). At each origin, every model sees only
the sales before it and forecasts the next `horizon` days; the forecast is then scored
against what really sold. Moving the origin forward step by step gives many honest
out-of-sample tests instead of one lucky or unlucky split.

    history ............|origin 1|-- 14 days scored --|
    history ..........................|origin 2|-- 14 days scored --|
    ...
"""
from __future__ import annotations

import numpy as np

from . import metrics
from .models import Window


def origins_for(n_days: int, horizon: int = 14, n_origins: int = 8, step: int = 14) -> list[int]:
    """Origins (index of the first forecast day), ending so the last window ends on the last day."""
    last = n_days - horizon
    origins = [last - step * k for k in range(n_origins)][::-1]
    if origins[0] < 2 * 7:
        raise ValueError("not enough history for this many origins")
    return origins


def make_window(panel, origin: int, horizon: int) -> Window:
    end = origin + horizon
    return Window(
        series_ids=[s.series_id for s in panel],
        kinds=[s.kind for s in panel],
        sales=np.vstack([s.sales[:origin] for s in panel]),
        promo=np.vstack([s.promo[:end] for s in panel]),
        price=np.vstack([s.price[:end] for s in panel]),
        event=np.vstack([s.event[:end] for s in panel]),
        dates=list(panel[0].dates[:end]),
        horizon=horizon,
    )


def run_backtest(panel, models, horizon: int = 14, n_origins: int = 8, step: int = 14,
                 keep_forecasts: bool = False) -> dict:
    """Returns {'records': [...], 'forecasts': {...}} where each record is one
    (model, series, origin) window with its MAE, MASE and sMAPE."""
    n_days = len(panel[0])
    records = []
    forecasts = {}
    for origin in origins_for(n_days, horizon, n_origins, step):
        w = make_window(panel, origin, horizon)
        actual = np.vstack([s.sales[origin:origin + horizon] for s in panel])
        for model in models:
            fc = np.asarray(model.forecast(w), float)
            assert fc.shape == actual.shape, (model.name, fc.shape, actual.shape)
            for i, s in enumerate(panel):
                hist = s.sales[:origin]
                err = np.abs(actual[i] - fc[i])
                promo_days = s.promo[origin:origin + horizon] == 1
                records.append({
                    "model": model.name, "series_id": s.series_id, "kind": s.kind,
                    "origin": origin, "origin_date": s.dates[origin].isoformat(),
                    "mae": metrics.mae(actual[i], fc[i]),
                    "mase": metrics.mase(actual[i], fc[i], hist),
                    "smape": metrics.smape(actual[i], fc[i]),
                    "abs_err_by_h": err.tolist(),
                    "scale": metrics.mase_scale(hist),
                    "promo_abs_err": float(err[promo_days].sum()), "promo_days": int(promo_days.sum()),
                    "plain_abs_err": float(err[~promo_days].sum()), "plain_days": int((~promo_days).sum()),
                })
            if keep_forecasts:
                forecasts[(model.name, origin)] = fc
    return {"records": records, "forecasts": forecasts, "horizon": horizon,
            "origins": origins_for(n_days, horizon, n_origins, step)}


def summarise(records, model_names, n_boot: int = 2000) -> dict:
    """Aggregate window records into the tables used in the README and the demo."""
    import collections

    by_model = collections.defaultdict(list)
    for r in records:
        by_model[r["model"]].append(r)
    out = {"overall": {}, "by_kind": {}, "by_horizon": {}, "wins": {}, "promo_vs_plain": {}}
    kinds = sorted({r["kind"] for r in records})
    for name in model_names:
        rs = by_model[name]
        mase_vals = [r["mase"] for r in rs]
        _, lo, hi = metrics.bootstrap_grouped_mean_ci(mase_vals, [r["series_id"] for r in rs], n_boot)
        out["overall"][name] = {
            "mae": float(np.mean([r["mae"] for r in rs])),
            "mase": float(np.mean(mase_vals)), "mase_ci": [lo, hi],
            "smape": float(np.mean([r["smape"] for r in rs])),
            "windows": len(rs),
        }
        out["by_kind"][name] = {k: float(np.mean([r["mase"] for r in rs if r["kind"] == k])) for k in kinds}
        H = len(rs[0]["abs_err_by_h"])
        out["by_horizon"][name] = [float(np.mean([r["abs_err_by_h"][h] / r["scale"] for r in rs])) for h in range(H)]
        pa = sum(r["promo_abs_err"] for r in rs); pd = sum(r["promo_days"] for r in rs)
        qa = sum(r["plain_abs_err"] for r in rs); qd = sum(r["plain_days"] for r in rs)
        out["promo_vs_plain"][name] = {"promo_mae": pa / pd if pd else None, "plain_mae": qa / qd if qd else None}
    # wins: which model had the lowest MAE in each (series, origin) window
    windows = collections.defaultdict(dict)
    for r in records:
        windows[(r["series_id"], r["origin"])][r["model"]] = r["mae"]
    counts = collections.Counter()
    for v in windows.values():
        best = min(v.values())
        winners = [m for m in model_names if v.get(m) == best]
        for m in winners:
            counts[m] += 1 / len(winners)
    out["wins"] = {m: counts[m] / len(windows) for m in model_names}
    return out


def paired_difference(records, model_a: str, model_b: str, n_boot: int = 2000) -> dict:
    """Mean MASE of model_a minus model_b over the same windows, with a series-level bootstrap."""
    a = {(r["series_id"], r["origin"]): r["mase"] for r in records if r["model"] == model_a}
    b = {(r["series_id"], r["origin"]): r["mase"] for r in records if r["model"] == model_b}
    keys = sorted(a)
    diffs = [a[k] - b[k] for k in keys]
    mean, lo, hi = metrics.bootstrap_grouped_mean_ci(diffs, [k[0] for k in keys], n_boot)
    return {"a": model_a, "b": model_b, "mean_diff": mean, "ci": [lo, hi]}
