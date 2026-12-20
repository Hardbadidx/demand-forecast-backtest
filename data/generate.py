"""Write the sample datasets.

    python data/generate.py   ->  data/dev_sales.csv (40 series x 730 days)
                                  data/holdout_sales.csv (50 series x 900 days)
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from forecastbt.data import make_panel, write_csv  # noqa: E402
from holdout_data import make_holdout_panel  # noqa: E402

if __name__ == "__main__":
    write_csv(make_panel(), ROOT / "data" / "dev_sales.csv")
    write_csv(make_holdout_panel(), ROOT / "data" / "holdout_sales.csv")
    print("wrote data/dev_sales.csv and data/holdout_sales.csv")
