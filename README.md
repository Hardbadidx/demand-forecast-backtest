# Demand Forecast Backtest

Forecasts daily retail demand 14 days ahead with four methods (naive, seasonal naive, Holt-Winters exponential smoothing and a global gradient-boosting model) and compares them honestly with a rolling-origin backtest, reporting MAE, MASE and sMAPE overall, by kind of product and by days ahead.

[![CI](https://github.com/Hardbadidx/demand-forecast-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/Hardbadidx/demand-forecast-backtest/actions/workflows/ci.yml)

**Live demo (runs in your browser):** https://hardbadidx.github.io/demand-forecast-backtest/

![Demand Forecast Backtest: forecast explorer showing actual sales, planned promotions and four forecasts](docs/screenshot.png)

## The problem

Retailers order stock from demand forecasts, and both kinds of error cost money: too little stock loses sales, too much ends in markdowns and waste.

- IHL Group estimated that "inventory distortion" (lost sales from out-of-stocks plus the cost of overstocks) would cost retailers **$1.77 trillion** worldwide in 2023 (Blair, 2023).
- Beating simple baselines is harder than it looks. In the M5 forecasting competition on Walmart sales, only **35.8%** of the 5,507 teams beat the seasonal-naive benchmark and only **7.5%** beat the best exponential-smoothing benchmark; the winner improved on it by 22.4%, and most top methods used LightGBM, a gradient-boosting library (Makridakis et al., 2022).
- A single train/test split can flatter a model. Rolling-origin evaluation, which re-forecasts from many successive points in time, makes out-of-sample tests more reliable (Tashman, 2000), and MASE gives an error measure that can be averaged across products of different sizes (Hyndman & Koehler, 2006).

So a junior ML engineer or data scientist who proposes a forecasting model should show, with a fair backtest, how much it beats the simple baselines, and where it does not.

## What it does

1. **Generates realistic sample data** (`forecastbt/data.py`): daily unit sales for products with a weekday pattern, a yearly season, planned promotions with price cuts, calendar events (Christmas Eve, a three-day autumn sale, New Year), and over-dispersed count noise. Five kinds of product: steady, trend, promo-driven, intermittent (slow movers with many zero days) and level shift.
2. **Runs four forecasters** (`forecastbt/models.py`), all forecasting 14 days ahead:
   - **Naive**: every future day sells what the last day sold.
   - **Seasonal naive**: each day sells what the same weekday sold last week.
   - **Holt-Winters exponential smoothing**: level, damped trend and weekly season, with smoothing parameters chosen per product by grid search on one-step-ahead error (written in NumPy).
   - **Gradient boosting** (scikit-learn `HistGradientBoostingRegressor`): one global model for all products, trained on many past origins, predicting sales divided by the recent mean from lags, weekday, season, and the *planned* promotions, prices and events for the forecast days. It is the only model that knows a promotion is coming.
3. **Backtests them with rolling origins** (`forecastbt/backtest.py`): 8 forecast origins two weeks apart; at each one every model sees only the sales before it (the window is sliced, so a model cannot see the future even by mistake; a test checks this for all four).
4. **Scores and compares** (`forecastbt/metrics.py`): MAE, MASE (scaled by the in-sample seasonal-naive error) and sMAPE per 14-day window; averages with 95% bootstrap intervals that resample whole products; paired differences between models; results by kind of product, by days ahead and on promotion days; and the share of windows each model wins.

## How to use it

Requires Python 3.10+ with numpy and scikit-learn.

```bash
git clone https://github.com/Hardbadidx/demand-forecast-backtest
cd demand-forecast-backtest
pip install -r requirements.txt
python -m forecastbt data/dev_sales.csv                 # all four models, 8 origins x 14 days
python -m forecastbt my_sales.csv --horizon 7 --origins 6 --step 7 --models seasonal_naive,gbm --json report.json
```

Your CSV needs one row per product per day with `series_id`, `date` (YYYY-MM-DD, no gaps) and `sales`; `kind`, `promo` (0/1), `price` and `event` are optional.

```python
from forecastbt import read_csv, all_models, run_backtest, summarise

panel = read_csv("data/dev_sales.csv")
models = all_models(loss="absolute_error")
res = run_backtest(panel, models, horizon=14, n_origins=8, step=14)
print(summarise(res["records"], [m.name for m in models])["overall"])
```

Experiments and tests:

```bash
python -m pytest -q                   # 36 tests, no API key, no downloads
python data/generate.py               # rebuild data/dev_sales.csv and data/holdout_sales.csv
python eval/tune.py                   # gradient-boosting settings, chosen on dev only
python eval/run_dev.py                # the dev backtest
python eval/run_holdout.py --verify   # reproduce the recorded held-out run
python eval/diagnostics.py            # wins and losses by kind of product
python eval/build_site_data.py        # data for the browser demo
```

## How accurate is it?

**Method.** The **dev set** is 40 products (8 of each kind) over 730 days from 1 January 2024; the scored windows start between 10 September and 17 December 2025, so they include Christmas. On dev I built the models and chose the gradient-boosting loss and learning rate from 6 settings by one rule fixed in advance, lowest mean MASE (`eval/tuning_grid.json`: absolute-error loss, learning rate 0.05). Then I **froze** the five files that decide every forecast and score (SHA-256 hashes in `eval/FROZEN.txt`, checked by a test and by CI) and only then wrote the **held-out set** (`eval/holdout_data.py`): 50 new products over 900 days from 1 March 2024, scored from late April to mid-August 2026 (a different season), with 30 products of the five dev kinds and 20 of **five kinds never seen on dev**: new products launched shortly before the backtest, a strong summer season, promotions followed by a dip, a permanent price rise, and stockouts (runs of zero sales). It was run **once**; the result is `eval/holdout_first_run.json`.

Each cell averages 320 (dev) or 400 (held-out) product-and-origin windows of 14 days. MASE below 1 means better than the seasonal-naive rule did in-sample. "Best in window" is the share of windows where the model had the lowest MAE (ties split).

**Dev (40 products, 8 origins)**

| Model | MAE (units/day) | MASE (95% CI) | sMAPE | Best in window |
|---|---|---|---|---|
| Naive | 22.24 | 1.078 (0.99–1.18) | 59.0% | 13.0% |
| Seasonal naive | 22.03 | 1.062 (0.97–1.16) | 55.9% | 3.9% |
| Holt-Winters | 17.18 | 0.819 (0.76–0.89) | 52.7% | 23.4% |
| **Gradient boosting** | 13.46 | 0.698 (0.63–0.77) | 49.6% | 59.7% |

**Held-out (50 products, 8 origins, first and only run)**

| Model | MAE (units/day) | MASE (95% CI) | sMAPE | Best in window |
|---|---|---|---|---|
| Naive | 21.15 | 1.992 (1.22–3.08) | 54.5% | 7.8% |
| Seasonal naive | 20.20 | 1.751 (1.15–2.57) | 50.9% | 4.8% |
| Holt-Winters | 16.07 | 1.469 (0.92–2.22) | 46.2% | 25.8% |
| **Gradient boosting** | 12.50 | 1.219 (0.77–1.81) | 41.4% | 61.8% |

**What the numbers say**

- **The ranking held on held-out data.** Gradient boosting had the lowest MAE, MASE and sMAPE on both sets, then Holt-Winters, then the two naive methods. Paired over the same held-out windows, boosting's MASE was 0.25 lower than Holt-Winters (95% CI 0.12 to 0.41) and 0.53 lower than seasonal naive (0.35 to 0.77).
- **Held-out MASE looks much worse than dev, and that is mostly the metric.** The new products sold nothing for most of their history, so the seasonal-naive error MASE divides by is close to zero and their MASE is 7.58 (boosting) to 12.71 (naive). Their sMAPE was ordinary (25.6% for boosting). Leaving that kind out, an analysis made after the run and not a change to it, held-out MASE is 0.666 (boosting), 0.780 (Holt-Winters), 0.991 (seasonal naive) and 1.060 (naive), close to dev.
- **Most of boosting's advantage comes from knowing the promotion calendar.** On promotion days its held-out MAE was 20.06 units against 31.57 for Holt-Winters; on other days 11.21 against 13.41. On promo-driven products its MASE was 0.48 against 0.82.

**Held-out MASE by kind of product** (* = kind never seen on dev; lowest in bold)

| Kind | Naive | Seasonal naive | Holt-Winters | Gradient boosting |
|---|---|---|---|---|
| Steady | 1.10 | 1.03 | 0.75 | **0.72** |
| Trend | 1.09 | 0.92 | 0.72 | **0.69** |
| Promo-driven | 0.97 | 1.01 | 0.82 | **0.48** |
| Intermittent | 0.95 | 1.05 | 0.86 | **0.79** |
| Level shift | 0.90 | 0.84 | 0.64 | **0.54** |
| New product* | 12.71 | 10.50 | 9.39 | **7.58** |
| Strong summer season* | 1.97 | 1.56 | 1.31 | **1.19** |
| Promo + after-dip* | 0.76 | 0.80 | 0.66 | **0.38** |
| Price rise* | 0.99 | 0.80 | 0.62 | **0.57** |
| Stockouts* | 0.93 | 0.95 | 0.71 | **0.69** |

**Where each model loses (held-out)**

- **Gradient boosting still lost to seasonal naive in 10.5% of held-out windows** (Holt-Winters in 15.2%, naive in 51.7%). A better average is not better every time.
- **Strong summer season: every model failed.** MASE was above 1 for all four (boosting 1.19, Holt-Winters 1.31). The scored windows run up to and past the July peak, and with about two and a half years of history none of the methods models a large yearly curve well.
- **Stockouts: boosting's edge almost disappears.** It beat Holt-Winters in only 16 of 32 windows, and Holt-Winters had the lowest error in 15 of them (boosting 12). Zero sales from an empty shelf look like zero demand to every model.
- **Slow movers: the naive forecast is often best.** On intermittent products it had the lowest error in 16 of 48 windows, often by forecasting the zero it last saw. Boosting's mean MASE is still lowest there (0.79).
- **Naive** is the worst model overall; among the dev kinds it does worst on steady and trending products (MASE 1.10 and 1.09), where yesterday's value ignores the weekday pattern. **Holt-Winters** falls furthest behind boosting on promotions (MASE 0.82 against 0.48 on promo-driven products), because it cannot see them coming.

## Limitations

- **Synthetic data, written by the same author as the models.** The held-out set adds new kinds of product, a new season and a new seed, but real sales have more causes (weather, competitors, substitutions, missing records) and real promotions are not always known in advance.
- **Point forecasts only.** Stock decisions need ranges (for example the 90th percentile of demand); the models do not produce prediction intervals.
- **Stockouts are not corrected.** A real system should treat zero sales on an empty shelf as missing demand, not as zero demand.
- **Small tuning budget and one boosting library.** Six settings were tried on dev; no LightGBM, deep learning or ensembles, which is what won M5.
- **Library versions matter a little.** The recorded runs used Python 3.13, numpy 2.5.3 and scikit-learn 1.9.1 (`eval/environment.json`). With scikit-learn 1.7 the gradient-boosting overall numbers move by up to 0.33%, so `run_holdout.py --verify` allows 3% for that model and 0.1% for the others.
- **MASE is unstable for products with almost no history**, as the new-product results show. Report it with sMAPE or MAE.
- One change was made to a frozen file after the held-out run: a fix in `forecastbt/models.py` for a crash on series with under one year of history (an all-empty feature column). It does not change any recorded forecast; both backtests were re-run and are byte-for-byte identical, and `eval/FROZEN.txt` records the original hash.

## Project layout

```text
demand-forecast-backtest/
├── forecastbt/
│   ├── data.py          # synthetic products, CSV read/write                   (frozen)
│   ├── metrics.py       # MAE, MASE, sMAPE, bootstrap intervals                (frozen)
│   ├── models.py        # naive, seasonal naive, Holt-Winters, gradient boosting (frozen)
│   ├── backtest.py      # rolling origins, window records, summaries          (frozen)
│   ├── config.py        # horizon, origins and the settings chosen on dev     (frozen)
│   └── __main__.py      # command line
├── data/
│   ├── generate.py      # writes the two CSVs
│   └── dev_sales.csv, holdout_sales.csv
├── eval/
│   ├── tune.py, run_dev.py, freeze.py, holdout_data.py, run_holdout.py, diagnostics.py, build_site_data.py, common.py
│   ├── FROZEN.txt
│   └── environment.json, tuning_grid.json, dev_results.json, holdout_first_run.json, diagnostics.json, *_records.json, *_forecasts.json
├── docs/                # demo data (site_data.js) and screenshot
├── index.html           # live demo (GitHub Pages)
├── tests/               # 36 pytest tests, incl. no-leakage checks and README/demo consistency
└── .github/workflows/ci.yml
```

## How this was built

I designed and directed this project and built it with Claude (Anthropic's AI assistant) as a coding partner. Every number above comes from the code and data in this repository and can be reproduced with the tests.

Kshitij Gund · [LinkedIn](https://www.linkedin.com/in/kshitijgund22)

## References

Blair, A. (2023, July 31). IHL study: Inventory distortion will cost retailers $1.77 trillion in 2023. *Retail TouchPoints*. https://www.retailtouchpoints.com/features/industry-insights/ihl-study-inventory-distortion-will-cost-retailers-1-77-trillion-in-2023

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001

Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting, 38*(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting, 16*(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0
