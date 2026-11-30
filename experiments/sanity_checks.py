"""Honesty checks on the daily model.
 1. shifted label: predict the return 2 bars ahead using the same features -> should be near the 1-bar IC if
    the edge is a slow factor, and ~0 if it was leakage of the 1-bar label.
 2. ablation: drop stock-level 'identity' features (volatility / illiquidity levels).
 3. era split: IC in the first vs second half of the test window.
"""
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd
from niftysignal import features as F, model as M
from niftysignal.config import TIMEFRAMES
from niftysignal.data import download, load_universe
from niftysignal.backtest import information_coefficient

cfg = TIMEFRAMES["1d"]
df = download(load_universe(100)["ticker"].tolist(), "1d")
out = {}
for name, h, drop in [("baseline", 1, []), ("label_shifted_2_bars", 2, []),
                      ("drop_vol_illiq_levels", 1, ["vol_12", "vol_48", "park_24", "illiq"])]:
    panel = F.build_panel(df, horizon=h)
    base = F.feature_columns()
    cols = [c for c in base if not any(c == d or c == d + "_cs" for d in drop)]
    F.feature_columns = lambda cols=cols: cols
    M.feature_columns = F.feature_columns
    preds, _ = M.walk_forward(panel, cfg.min_train, cfg.n_folds)
    ic = information_coefficient(preds)
    mid = preds["ts"].sort_values().iloc[len(preds) // 2]
    out[name] = {**ic, "ic_first_half": information_coefficient(preds[preds.ts < mid])["ic_mean"],
                 "ic_second_half": information_coefficient(preds[preds.ts >= mid])["ic_mean"]}
    F.feature_columns = lambda base=base: base
    print(name, out[name], flush=True)
json.dump(out, open("results/sanity_1d.json", "w"), indent=2)
