"""Information coefficient and a cost-aware long/short quantile backtest."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def information_coefficient(p: pd.DataFrame, col: str = "pred") -> dict:
    ic = p.groupby("ts").apply(lambda g: spearmanr(g[col], g["excess"])[0] if len(g) > 5 else np.nan).dropna()
    t = ic.mean() / (ic.std() / np.sqrt(len(ic))) if len(ic) > 2 and ic.std() > 0 else float("nan")
    return {"ic_mean": float(ic.mean()), "ic_t": float(t), "ic_hit_rate": float((ic > 0).mean())}


def long_short(p: pd.DataFrame, bars_per_day: int, cost_bps: float, q: float = 0.1,
               col: str = "pred") -> tuple[pd.Series, pd.Series, dict]:
    """Each bar: long top-q, short bottom-q by prediction, equal weight, cost on turnover."""
    prev_l: set = set()
    prev_s: set = set()
    gross, net = {}, {}
    for ts, g in p.sort_values("ts").groupby("ts"):
        k = max(int(len(g) * q), 1)
        g = g.sort_values(col)
        s, l = g.head(k), g.tail(k)
        ls, ss = set(l["ticker"]), set(s["ticker"])
        tl = 2 * (1 - len(ls & prev_l) / k) if prev_l else 2.0
        ts_ = 2 * (1 - len(ss & prev_s) / k) if prev_s else 2.0
        gr = 0.5 * (l["fwd_ret"].mean() - s["fwd_ret"].mean())
        gross[ts] = gr
        net[ts] = gr - 0.5 * (tl + ts_) * cost_bps / 1e4
        prev_l, prev_s = ls, ss
    gross, net = pd.Series(gross), pd.Series(net)
    ann = np.sqrt(bars_per_day * 252)
    stats = {
        "gross_sharpe": float(gross.mean() / gross.std() * ann) if gross.std() > 0 else float("nan"),
        "net_sharpe": float(net.mean() / net.std() * ann) if net.std() > 0 else float("nan"),
        "gross_bps_per_bar": float(gross.mean() * 1e4),
        "net_bps_per_bar": float(net.mean() * 1e4),
        "net_total_return_pct": float(((1 + net).prod() - 1) * 100),
        "max_drawdown_pct": float(((1 + net).cumprod() / (1 + net).cumprod().cummax() - 1).min() * 100),
        "hit_rate_net": float((net > 0).mean()),
    }
    return gross, net, stats
