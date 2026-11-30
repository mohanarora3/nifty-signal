"""Timeframe settings. Yahoo limits how far back intraday bars go."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TF:
    name: str
    interval: str       # yfinance interval
    period: str         # history requested
    bars_per_day: int   # NSE session 09:15-15:30 = 375 minutes
    min_train: int      # min number of distinct timestamps before first test fold
    n_folds: int


TIMEFRAMES = {
    "5m": TF("5m", "5m", "60d", 75, 1500, 5),
    "15m": TF("15m", "15m", "60d", 25, 600, 5),
    "1h": TF("1h", "1h", "730d", 7, 1500, 6),
    "1d": TF("1d", "1d", "10y", 1, 1000, 6),
}
COST_BPS = {"5m": 5.0, "15m": 5.0, "1h": 5.0, "1d": 5.0}  # one-way, cost per unit turnover
