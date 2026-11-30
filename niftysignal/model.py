"""Walk-forward (expanding window, embargoed) LightGBM classifier."""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from .features import feature_columns

PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=15,
              min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
              reg_lambda=5.0, verbose=-1, n_jobs=4, random_state=7)


def make_folds(ts_sorted: np.ndarray, min_train: int, n_folds: int, embargo: int = 2):
    """Yield (train_ts_cutoff, test_start, test_end) over unique timestamps."""
    n = len(ts_sorted)
    if n <= min_train + n_folds:
        raise ValueError("not enough history for requested folds")
    edges = np.linspace(min_train, n, n_folds + 1, dtype=int)
    for a, b in zip(edges[:-1], edges[1:]):
        yield ts_sorted[max(a - embargo, 0) - 1], ts_sorted[a], ts_sorted[b - 1]


def walk_forward(panel: pd.DataFrame, min_train: int, n_folds: int, cache: str | None = None):
    cols = feature_columns()
    data = panel.dropna(subset=["y"]).copy()
    ts_sorted = np.sort(data["ts"].unique())
    preds, importances = [], []
    import os, pickle
    for k, (cutoff, t0, t1) in enumerate(make_folds(ts_sorted, min_train, n_folds)):
        cf = f"{cache}_fold{k}.pkl" if cache else None
        if cf and os.path.exists(cf):          # resume long runs fold by fold
            out, imp = pickle.load(open(cf, "rb"))
            preds.append(out); importances.append(imp); continue
        tr = data[data["ts"] <= cutoff]
        te = data[(data["ts"] >= t0) & (data["ts"] <= t1)]
        m = lgb.LGBMClassifier(**PARAMS).fit(tr[cols], tr["y"])
        out = te[["ts", "ticker", "fwd_ret", "excess", "y", "ret_1", "ret_6"]].copy()
        out["pred"] = m.predict_proba(te[cols])[:, 1]
        imp = pd.Series(m.booster_.feature_importance("gain"), index=cols)
        if cf:
            pickle.dump((out, imp), open(cf, "wb"))
        preds.append(out)
        importances.append(imp)
    return pd.concat(preds), pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)


def fit_final(panel: pd.DataFrame):
    cols = feature_columns()
    d = panel.dropna(subset=["y"])
    return lgb.LGBMClassifier(**PARAMS).fit(d[cols], d["y"])


def classification_metrics(p: pd.DataFrame) -> dict:
    return {
        "auc": float(roc_auc_score(p["y"], p["pred"])),
        "accuracy": float(((p["pred"] > 0.5) == (p["y"] == 1)).mean()),
        "n_predictions": int(len(p)),
    }
