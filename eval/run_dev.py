"""Run the dev backtest: 40 synthetic series (8 per kind), 730 days, 8 origins x 14 days.

Writes eval/dev_results.json (summary tables), eval/dev_records.json (every window)
and eval/dev_forecasts.json (forecasts for the browser demo).
"""
import json

from common import EVAL, evaluate, forecasts_payload, records_payload, rounded, save_json
from forecastbt.data import make_panel


def main():
    panel = make_panel()
    res, summary, names = evaluate(panel)
    save_json(summary, EVAL / "dev_results.json")
    save_json(records_payload(res), EVAL / "dev_records.json")
    (EVAL / "dev_forecasts.json").write_text(json.dumps(rounded(forecasts_payload(panel, res, names))) + "\n")
    for m in names:
        o = summary["overall"][m]
        print(f"{m:15s} MAE={o['mae']:7.3f} MASE={o['mase']:.3f} [{o['mase_ci'][0]:.3f}, {o['mase_ci'][1]:.3f}] "
              f"sMAPE={o['smape']:6.2f} wins={summary['wins'][m]:.3f}")


if __name__ == "__main__":
    main()
