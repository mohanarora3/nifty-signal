from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import TIMEFRAMES, COST_BPS
from .data import load_universe, download
from .features import build_panel
from .model import walk_forward, classification_metrics, fit_final
from .backtest import information_coefficient, long_short

RES = os.environ.get("NS_RESULTS", os.path.join(os.path.dirname(os.path.dirname(__file__)), "results"))


def pick_tickers(n: int) -> list[str]:
    return load_universe(n)["ticker"].tolist()


def run_timeframe(tf: str, n_stocks: int, refresh: bool = False) -> dict:
    cfg = TIMEFRAMES[tf]
    tickers = pick_tickers(n_stocks)
    df = download(tickers, tf, refresh)
    from .data import DATA_DIR
    pk = os.path.join(DATA_DIR, f"panel_{tf}_{n_stocks}.pkl")
    if os.path.exists(pk):
        panel = pd.read_pickle(pk)
    else:
        panel = build_panel(df, horizon=1)
        panel.to_pickle(pk)
    preds, imp = walk_forward(panel, cfg.min_train, cfg.n_folds,
                              cache=os.path.join(DATA_DIR, f"wf_{tf}_{n_stocks}"))
    res = {"timeframe": tf, "stocks": int(df["ticker"].nunique()), "bars": int(len(df)),
           "test_from": str(preds["ts"].min()), "test_to": str(preds["ts"].max())}
    res.update(classification_metrics(preds))
    res.update(information_coefficient(preds))
    # naive baselines on the same test window: short-term reversal and momentum
    preds["rev"] = -preds["ret_1"]
    preds["mom"] = preds["ret_6"]
    res["baseline_reversal_ic"] = information_coefficient(preds, "rev")["ic_mean"]
    res["baseline_momentum_ic"] = information_coefficient(preds, "mom")["ic_mean"]
    gross, net, stats = long_short(preds, cfg.bars_per_day, COST_BPS[tf])
    res.update(stats)
    # random-signal control: the same backtest on shuffled predictions
    rng = np.random.default_rng(0)
    shuf = preds.copy()
    shuf["pred"] = shuf.groupby("ts")["pred"].transform(lambda s: rng.permutation(s.values))
    res["random_control_net_sharpe"] = long_short(shuf, cfg.bars_per_day, COST_BPS[tf])[2]["net_sharpe"]
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(os.path.join(RES, f"metrics_{tf}.json"), "w"), indent=2)
    imp.head(15).to_csv(os.path.join(RES, f"importance_{tf}.csv"), header=["gain"])
    # plots
    fig, ax = plt.subplots(figsize=(8, 3.5))
    (1 + gross).cumprod().plot(ax=ax, label="gross")
    (1 + net).cumprod().plot(ax=ax, label=f"net ({COST_BPS[tf]:.0f} bps/side)")
    ax.set_title(f"{tf}: walk-forward long/short, top vs bottom decile"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(RES, f"equity_{tf}.png"), dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.head(12)[::-1].plot.barh(ax=ax); ax.set_title(f"{tf}: top features (gain)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, f"importance_{tf}.png"), dpi=110); plt.close(fig)
    return res


def latest_signals(tf: str, n_stocks: int, top: int = 10) -> pd.DataFrame:
    """Train on everything labelled, then rank stocks on the most recent bar."""
    from .features import feature_columns
    tickers = pick_tickers(n_stocks)
    df = download(tickers, tf)
    panel = build_panel(df, horizon=1)
    model = fit_final(panel)
    last = panel[panel["ts"] == panel["ts"].max()].copy()
    last["p_outperform"] = model.predict_proba(last[feature_columns()])[:, 1]
    last = last.sort_values("p_outperform", ascending=False)
    return pd.concat([last.head(top), last.tail(top)])[["ts", "ticker", "p_outperform"]]
