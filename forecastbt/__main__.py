"""Command line: backtest the four forecasters on a long-format CSV.

    python -m forecastbt data/dev_sales.csv
    python -m forecastbt my_sales.csv --horizon 7 --origins 6 --step 7 --json report.json
"""
import argparse
import json
import sys

from . import config
from .backtest import run_backtest, summarise
from .data import read_csv
from .models import GradientBoosting, HoltWinters, Naive, SeasonalNaive

MODELS = {"naive": Naive, "seasonal_naive": SeasonalNaive, "holt_winters": HoltWinters,
          "gbm": lambda: GradientBoosting(**config.GBM_PARAMS)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m forecastbt", description=__doc__.splitlines()[0])
    ap.add_argument("csv", help="columns: series_id, date, sales [, kind, promo, price, event]")
    ap.add_argument("--horizon", type=int, default=config.HORIZON)
    ap.add_argument("--origins", type=int, default=config.N_ORIGINS)
    ap.add_argument("--step", type=int, default=config.STEP)
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated subset of " + ",".join(MODELS))
    ap.add_argument("--json", help="write the summary to this file")
    a = ap.parse_args(argv)

    names = [m.strip() for m in a.models.split(",") if m.strip()]
    unknown = [m for m in names if m not in MODELS]
    if unknown:
        ap.error(f"unknown model(s): {unknown}")
    panel = read_csv(a.csv)
    models = [MODELS[m]() for m in names]
    res = run_backtest(panel, models, a.horizon, a.origins, a.step)
    s = summarise(res["records"], names, n_boot=500)

    print(f"{len(panel)} series, {len(res['origins'])} origins x {a.horizon} days\n")
    print(f"{'model':16s}{'MAE':>9s}{'MASE':>8s}{'sMAPE':>8s}{'wins':>7s}")
    for m in names:
        o = s["overall"][m]
        print(f"{m:16s}{o['mae']:9.3f}{o['mase']:8.3f}{o['smape']:8.2f}{s['wins'][m]:7.1%}")
    kinds = list(next(iter(s["by_kind"].values())))
    if len(kinds) > 1:
        print("\nMASE by kind")
        print(f"{'kind':16s}" + "".join(f"{m[:12]:>14s}" for m in names))
        for k in kinds:
            print(f"{k:16s}" + "".join(f"{s['by_kind'][m][k]:14.3f}" for m in names))
    best = min(names, key=lambda m: s["overall"][m]["mase"])
    print(f"\nLowest mean MASE: {best}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(s, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
