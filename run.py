import warnings; warnings.filterwarnings("ignore")
"""CLI:  python run.py backtest --stocks 100 --tf 5m 15m 1h 1d
        python run.py signals  --stocks 100 --tf 15m
"""
import argparse
import json
from niftysignal.config import TIMEFRAMES
from niftysignal.pipeline import run_timeframe, latest_signals

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["backtest", "signals"])
ap.add_argument("--stocks", type=int, default=100, help="first N names of the Nifty 500 list")
ap.add_argument("--tf", nargs="+", default=list(TIMEFRAMES), choices=list(TIMEFRAMES))
ap.add_argument("--refresh", action="store_true")
a = ap.parse_args()
for tf in a.tf:
    if a.cmd == "backtest":
        print(json.dumps(run_timeframe(tf, a.stocks, a.refresh), indent=2))
    else:
        print(tf); print(latest_signals(tf, a.stocks).to_string(index=False))
