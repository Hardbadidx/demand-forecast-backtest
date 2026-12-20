"""Run the held-out backtest ONCE and record the result.

    python eval/run_holdout.py            # first and only run: writes eval/holdout_first_run.json
    python eval/run_holdout.py --verify   # re-run and check it reproduces the recorded numbers

Refuses to run if a frozen file changed, and refuses to overwrite the recorded first run.
"""
import argparse
import datetime as dt
import json
import sys

import numpy as np

from common import EVAL, ROOT, evaluate, forecasts_payload, records_payload, rounded, save_json
from freeze import current_hashes, recorded_hashes
from holdout_data import make_holdout_panel

FIRST_RUN = EVAL / "holdout_first_run.json"
GBM_TOL = 0.03  # 3% relative


def check_frozen():
    rec, cur = recorded_hashes(), current_hashes()
    changed = [f for f in rec if rec[f] != cur.get(f)]
    if changed:
        sys.exit(f"frozen files changed since the freeze: {changed}")


def compare(a, b, path="", tol=1e-3):
    """Numbers must agree to a relative tolerance. Gradient-boosting numbers get a wider one
    (GBM_TOL): other scikit-learn versions bin features slightly differently. The recorded run
    used the versions in eval/environment.json."""
    if ".gbm" in path or path.startswith("gbm"):
        tol = max(tol, GBM_TOL)
    bad = []
    if isinstance(a, dict):
        for k in a:
            if k in ("run_at",):
                continue
            bad += compare(a[k], b.get(k) if isinstance(b, dict) else None, f"{path}.{k}", tol)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return [path]
        for i, (x, y) in enumerate(zip(a, b)):
            bad += compare(x, y, f"{path}[{i}]", tol)
    elif isinstance(a, float) or isinstance(b, float):
        if b is None or abs(a - b) > tol * max(1.0, abs(a)):
            bad.append(f"{path}: {a} vs {b}")
    elif a != b:
        bad.append(f"{path}: {a} vs {b}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    check_frozen()
    if FIRST_RUN.exists() and not args.verify:
        sys.exit("held-out set already run once; use --verify to reproduce it")
    panel = make_holdout_panel()
    res, summary, names = evaluate(panel)
    summary = json.loads(json.dumps(rounded(summary)))
    if args.verify:
        recorded = json.loads(FIRST_RUN.read_text())["summary"]
        bad = compare(recorded["overall"], summary["overall"]) + compare(recorded["by_kind"], summary["by_kind"])
        worst = max((abs(recorded["overall"]["gbm"][k] - summary["overall"]["gbm"][k]) / abs(recorded["overall"]["gbm"][k])
                     for k in ("mae", "mase", "smape")), default=0)
        print(f"largest relative change in the gradient-boosting overall numbers: {worst:.2%}")
        if bad:
            print("MISMATCH:\n" + "\n".join(bad[:20]))
            sys.exit(1)
        print("held-out run reproduced within tolerance")
        return
    save_json({"run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               "frozen": recorded_hashes(), "summary": summary}, FIRST_RUN)
    save_json(records_payload(res), EVAL / "holdout_records.json")
    (EVAL / "holdout_forecasts.json").write_text(json.dumps(rounded(forecasts_payload(panel, res, names))) + "\n")
    for m in names:
        o = summary["overall"][m]
        print(f"{m:15s} MAE={o['mae']:7.3f} MASE={o['mase']:.3f} [{o['mase_ci'][0]:.3f}, {o['mase_ci'][1]:.3f}] "
              f"sMAPE={o['smape']:6.2f} wins={summary['wins'][m]:.3f}")


if __name__ == "__main__":
    main()
