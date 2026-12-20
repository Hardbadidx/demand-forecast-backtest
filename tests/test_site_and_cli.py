import json
import pathlib
import re

from forecastbt.__main__ import main
from forecastbt.data import make_panel, write_csv

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_site():
    js = (ROOT / "docs" / "site_data.js").read_text()
    return json.loads(js[js.index("{"):js.rstrip().rindex(";")])


def test_site_data_matches_recorded_results():
    site = load_site()
    dev = json.loads((ROOT / "eval" / "dev_results.json").read_text())
    hold = json.loads((ROOT / "eval" / "holdout_first_run.json").read_text())["summary"]
    assert site["dev"]["summary"] == dev
    assert site["holdout"]["summary"] == hold
    assert len(site["holdout"]["forecasts"]["series"]) == 50
    s = site["holdout"]["forecasts"]["series"][0]
    assert len(s["fc"]["gbm"]) == 8 and len(s["fc"]["gbm"][0]) == 14


def test_index_html_loads_nothing_external():
    html = (ROOT / "index.html").read_text()
    srcs = re.findall(r'<(?:script|link|img)[^>]+(?:src|href)="([^"]+)"', html)
    assert srcs == ["docs/site_data.js"]


def test_cli_runs_on_a_csv(tmp_path, capsys):
    f = tmp_path / "s.csv"
    write_csv(make_panel(1, 120, seed=9), f)
    out = tmp_path / "r.json"
    assert main([str(f), "--horizon", "7", "--origins", "2", "--step", "7",
                 "--models", "naive,seasonal_naive,holt_winters", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Lowest mean MASE" in text and "MASE by kind" in text
    assert set(json.loads(out.read_text())["overall"]) == {"naive", "seasonal_naive", "holt_winters"}
