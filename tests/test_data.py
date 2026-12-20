import datetime as dt

import numpy as np
import pytest

from forecastbt.data import KINDS, make_panel, read_csv, write_csv


def test_panel_is_deterministic_and_has_all_kinds():
    a, b = make_panel(2, 120, seed=5), make_panel(2, 120, seed=5)
    assert [s.kind for s in a] == [k for k in KINDS for _ in range(2)]
    for s, t in zip(a, b):
        assert np.array_equal(s.sales, t.sales) and np.array_equal(s.promo, t.promo)


def test_sales_are_counts_and_intermittent_has_zeros():
    p = make_panel(3, 365, seed=1)
    for s in p:
        assert (s.sales >= 0).all() and np.allclose(s.sales, np.round(s.sales))
    inter = np.concatenate([s.sales for s in p if s.kind == "intermittent"])
    steady = np.concatenate([s.sales for s in p if s.kind == "steady"])
    assert (inter == 0).mean() > 0.2 and (steady == 0).mean() < 0.01


def test_promotions_lift_sales_and_cut_price():
    p = [s for s in make_panel(4, 730, seed=3) if s.kind == "promo"]
    for s in p:
        assert s.sales[s.promo == 1].mean() > 1.3 * s.sales[s.promo == 0].mean()
        assert s.price[s.promo == 1].max() < s.price[s.promo == 0].min()


def test_christmas_event_flagged():
    s = make_panel(1, 400, seed=1, start=dt.date(2024, 1, 1))[0]
    i = [d.isoformat() for d in s.dates].index("2024-12-24")
    assert s.event[i] == 4


def test_csv_round_trip(tmp_path):
    p = make_panel(1, 60, seed=2)
    f = tmp_path / "x.csv"
    write_csv(p, f)
    q = read_csv(f)
    assert [s.series_id for s in q] == [s.series_id for s in p]
    for s, t in zip(p, q):
        assert np.array_equal(s.sales, t.sales) and np.allclose(s.price, t.price)
        assert s.dates == t.dates


def test_csv_with_gap_is_rejected(tmp_path):
    f = tmp_path / "gap.csv"
    f.write_text("series_id,date,sales\na,2024-01-01,3\na,2024-01-03,4\n")
    with pytest.raises(ValueError, match="consecutive"):
        read_csv(f)


def test_csv_minimal_columns(tmp_path):
    f = tmp_path / "min.csv"
    f.write_text("series_id,date,sales\n" + "".join(f"a,2024-01-{d:02d},{d}\n" for d in range(1, 11)))
    s = read_csv(f)[0]
    assert s.kind == "unknown" and s.promo.sum() == 0 and len(s) == 10
