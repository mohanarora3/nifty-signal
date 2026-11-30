"""Universe + price download with on-disk caching."""
from __future__ import annotations
import io
import os
import urllib.request
import pandas as pd
import yfinance as yf

from .config import TIMEFRAMES

NSE_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def load_universe(n: int | None = None) -> pd.DataFrame:
    """Official Nifty 500 constituent list from NSE. Falls back to the cached copy."""
    path = os.path.join(DATA_DIR, "nifty500list.csv")
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        req = urllib.request.Request(NSE_URL, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=20).read()
        open(path, "wb").write(raw)
    except Exception:
        if not os.path.exists(path):
            raise
    df = pd.read_csv(path)
    df["ticker"] = df["Symbol"] + ".NS"
    return df.head(n) if n else df


def download(tickers: list[str], tf: str, refresh: bool = False) -> pd.DataFrame:
    """Return long OHLCV frame indexed by (ts, ticker). Cached per timeframe."""
    cfg = TIMEFRAMES[tf]
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"ohlcv_{tf}.csv.gz")
    if os.path.exists(path) and not refresh:
        df = pd.read_csv(path, parse_dates=["ts"])
        have = set(df["ticker"].unique())
        # a few delisted/new symbols never return data, so accept >=90% coverage
        if len(have & set(tickers)) >= 0.9 * len(tickers):
            return df[df["ticker"].isin(tickers)].reset_index(drop=True)
    raw = yf.download(tickers, interval=cfg.interval, period=cfg.period,
                      group_by="ticker", auto_adjust=True, progress=False, threads=True)
    frames = []
    for t in tickers:
        try:
            d = raw[t].dropna(how="any").copy()
        except KeyError:
            continue
        if d.empty:
            continue
        d.columns = [c.lower() for c in d.columns]
        d.index.name = "ts"
        d = d.reset_index()
        d["ticker"] = t
        frames.append(d[["ts", "ticker", "open", "high", "low", "close", "volume"]])
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df.to_csv(path, index=False)
    return df
