"""Backtest settings and the gradient-boosting settings chosen on the dev set.

These were fixed before the held-out set was written (see eval/FROZEN.txt).
"""
HORIZON = 14      # forecast the next 14 days
N_ORIGINS = 8     # eight forecast origins ...
STEP = 14         # ... two weeks apart: the last 112 days are scored

# Chosen by eval/tune.py: lowest mean MASE on the dev backtest.
GBM_PARAMS = {"loss": "absolute_error", "learning_rate": 0.05, "max_iter": 250}
