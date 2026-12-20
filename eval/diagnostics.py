"""Where each model wins and loses, on dev and held-out (read from the recorded window files).

Nothing here changes a model or the recorded first run; it only slices the window records.
Writes eval/diagnostics.json.
"""
import collections
import json

import numpy as np

from common import EVAL, save_json

MODELS = ["naive", "seasonal_naive", "holt_winters", "gbm"]


def analyse(records):
    win = collections.defaultdict(dict)
    for r in records:
        win[(r["series_id"], r["origin_date"])][r["model"]] = r
    kinds = sorted({r["kind"] for r in records})
    out = {"by_kind": {}, "median_mase": {}, "excluding_new_product": {}, "loses_to_seasonal_naive": {},
           "gbm_vs_holt_winters_by_kind": {}, "worst_windows": {}}
    for m in MODELS:
        vals = [r["mase"] for r in records if r["model"] == m]
        out["median_mase"][m] = float(np.median(vals))
        ex = [r for r in records if r["model"] == m and r["kind"] != "new_product"]
        out["excluding_new_product"][m] = {"mase": float(np.mean([r["mase"] for r in ex])),
                                           "mae": float(np.mean([r["mae"] for r in ex])),
                                           "smape": float(np.mean([r["smape"] for r in ex])),
                                           "windows": len(ex)}
        if m != "seasonal_naive":
            lose = [w for w in win.values() if w[m]["mae"] > w["seasonal_naive"]["mae"]]
            out["loses_to_seasonal_naive"][m] = {"share": len(lose) / len(win),
                                                 "by_kind": dict(collections.Counter(w[m]["kind"] for w in lose))}
        worst = sorted((r for r in records if r["model"] == m), key=lambda r: -r["mase"])[:3]
        out["worst_windows"][m] = [{k: r[k] for k in ("series_id", "origin_date", "mase", "mae")} for r in worst]
    for k in kinds:
        ws = [w for w in win.values() if w["gbm"]["kind"] == k]
        row = {m: float(np.mean([w[m]["mase"] for w in ws])) for m in MODELS}
        row_mae = {m: float(np.mean([w[m]["mae"] for w in ws])) for m in MODELS}
        row_smape = {m: float(np.mean([w[m]["smape"] for w in ws])) for m in MODELS}
        best = min(row, key=row.get)
        out["by_kind"][k] = {"mase": row, "mae": row_mae, "smape": row_smape, "best": best, "windows": len(ws),
                             "wins": {m: sum(1 for w in ws if min(w, key=lambda x: w[x]["mae"]) == m) for m in MODELS}}
        g = sum(1 for w in ws if w["gbm"]["mae"] < w["holt_winters"]["mae"])
        out["gbm_vs_holt_winters_by_kind"][k] = {"gbm_better": g, "windows": len(ws)}
    return out


def main():
    res = {}
    for name in ("dev", "holdout"):
        recs = json.loads((EVAL / f"{name}_records.json").read_text())
        res[name] = analyse(recs)
    save_json(res, EVAL / "diagnostics.json")
    print(json.dumps(json.loads((EVAL / "diagnostics.json").read_text()), indent=1)[:6000])


if __name__ == "__main__":
    main()
