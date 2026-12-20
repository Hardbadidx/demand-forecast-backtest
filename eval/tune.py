"""Choose the gradient-boosting loss and learning rate on the DEV backtest only.

Selection rule, fixed before running: lowest mean MASE over all dev windows.
Writes eval/tuning_grid.json. The chosen setting is then copied into forecastbt/config.py.
"""
import itertools

from common import EVAL, evaluate, save_json
from forecastbt.data import make_panel

GRID = {"loss": ["squared_error", "poisson", "absolute_error"], "learning_rate": [0.05, 0.1]}


def main():
    panel = make_panel()  # the dev panel
    rows = []
    for loss, lr in itertools.product(GRID["loss"], GRID["learning_rate"]):
        params = {"loss": loss, "learning_rate": lr, "max_iter": 250}
        _, summary, _ = evaluate(panel, params, n_boot=200, keep_forecasts=False)
        g = summary["overall"]["gbm"]
        rows.append({**params, "mase": g["mase"], "mae": g["mae"], "smape": g["smape"]})
        print(f"{loss:15s} lr={lr:<5} MASE={g['mase']:.4f} MAE={g['mae']:.3f} sMAPE={g['smape']:.2f}")
    best = min(rows, key=lambda r: r["mase"])
    print("chosen:", best)
    save_json({"selection_rule": "lowest mean MASE on dev", "grid": rows, "chosen": best}, EVAL / "tuning_grid.json")


if __name__ == "__main__":
    main()
