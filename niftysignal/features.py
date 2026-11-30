"""Chart-free numeric features. Everything is computed from past bars only (no look-ahead).

Concepts used:
  * log returns over several lags (momentum / reversal)
  * realised volatility and Parkinson (high-low) volatility
  * RSI, MACD histogram, Bollinger z-score  (as numbers, not drawn indicators)
  * volume shock, Amihud-style illiquidity
  * candle shape as numbers (body, upper/lower wick ratios)
  * intraday seasonality (bar-of-day, day-of-week)
  * cross-sectional ranks: each feature ranked across stocks at each timestamp, so the
    model sees "relative to the rest of the market", which removes market-wide drift.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

BASE = ["ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "vol_12", "vol_48", "park_24",
        "rsi_14", "macd_h", "bb_z", "vol_shock", "illiq", "body", "up_wick", "lo_wick",
        "dist_hi_48", "dist_lo_48"]


def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def stock_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("ts")
    c, h, l, o, v = g["close"], g["high"], g["low"], g["open"], g["volume"].astype(float)
    lr = np.log(c).diff()
    f = pd.DataFrame(index=g.index)
    for k in (1, 3, 6, 12, 24):
        f[f"ret_{k}"] = np.log(c).diff(k)
    f["vol_12"] = lr.rolling(12).std()
    f["vol_48"] = lr.rolling(48).std()
    f["park_24"] = np.sqrt((np.log(h / l) ** 2).rolling(24).mean() / (4 * np.log(2)))
    f["rsi_14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_h"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_z"] = (c - ma) / sd.replace(0, np.nan)
    f["vol_shock"] = np.log1p(v) - np.log1p(v.rolling(48).mean())
    f["illiq"] = (lr.abs() / (c * v).replace(0, np.nan)).rolling(24).mean()
    rng = (h - l).replace(0, np.nan)
    f["body"] = (c - o) / rng
    f["up_wick"] = (h - np.maximum(c, o)) / rng
    f["lo_wick"] = (np.minimum(c, o) - l) / rng
    f["dist_hi_48"] = c / h.rolling(48).max() - 1
    f["dist_lo_48"] = c / l.rolling(48).min() - 1
    f["illiq"] = np.log1p(f["illiq"] * 1e9)
    return f


def build_panel(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Return panel with features, cross-sectional ranks, forward return, and target."""
    df = df.sort_values(["ticker", "ts"]).reset_index(drop=True)
    feats = pd.concat([stock_features(g).astype("float32") for _, g in df.groupby("ticker")]).loc[df.index]
    df["close"] = df["close"].astype("float32")
    panel = pd.concat([df[["ts", "ticker", "close"]], feats], axis=1)
    # forward return over `horizon` bars, never crossing a day boundary
    day = panel["ts"].dt.normalize()
    fwd = panel.groupby("ticker")["close"].shift(-horizon) / panel["close"] - 1
    panel["fwd_ret"] = fwd.astype("float32")
    # intraday bars: drop labels that would span the overnight gap (daily data has one bar per day)
    intraday = bool(day.groupby(panel["ticker"]).apply(lambda s: s.duplicated().any()).any())
    if intraday:
        same_day = day == day.groupby(panel["ticker"]).shift(-horizon)
        panel.loc[~same_day, "fwd_ret"] = np.nan
    # time-of-day seasonality
    panel["tod"] = (panel["ts"].dt.hour * 60 + panel["ts"].dt.minute).astype("int16")
    panel["dow"] = panel["ts"].dt.dayofweek.astype("int8")
    # cross-sectional rank of every feature at each timestamp, scaled to [-0.5, 0.5]
    grp = panel.groupby("ts")
    for col in BASE:
        panel[f"{col}_cs"] = (grp[col].rank(pct=True) - 0.5).astype("float32")
    # market-neutral target: did the stock beat the cross-sectional median next bar?
    med = grp["fwd_ret"].transform("median")
    panel["excess"] = (panel["fwd_ret"] - med).astype("float32")
    panel["y"] = (panel["excess"] > 0).astype(int)
    panel.loc[panel["fwd_ret"].isna(), ["y", "excess"]] = np.nan
    # require enough stocks per timestamp for a meaningful cross-section
    n = grp["close"].transform("count")
    keep = (n >= 10).values
    if not keep.all():
        panel = panel.loc[keep].reset_index(drop=True)
    for c in panel.select_dtypes("float32").columns:   # in place, column by column (memory)
        v = panel[c].values
        v[np.isinf(v)] = np.nan
    return panel


def feature_columns() -> list[str]:
    return BASE + [f"{c}_cs" for c in BASE] + ["tod", "dow"]
