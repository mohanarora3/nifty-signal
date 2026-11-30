import numpy as np, pandas as pd
from niftysignal.features import stock_features, build_panel, feature_columns
from niftysignal.model import make_folds


def synth(n=3000, tickers=12, seed=1):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01 09:15", periods=n, freq="15min")
    ts = ts[(ts.hour * 60 + ts.minute >= 555) & (ts.hour * 60 + ts.minute <= 915)]
    rows = []
    for k in range(tickers):
        c = 100 * np.exp(np.cumsum(rng.normal(0, .002, len(ts))))
        rows.append(pd.DataFrame({"ts": ts, "ticker": f"T{k}", "open": c, "high": c * 1.001,
                                  "low": c * .999, "close": c, "volume": rng.integers(1e3, 1e5, len(ts))}))
    return pd.concat(rows, ignore_index=True)


def test_features_use_only_past():
    df = synth()
    g = df[df.ticker == "T0"].reset_index(drop=True)
    full = stock_features(g)
    cut = stock_features(g.iloc[:200])
    # features at bar 199 must be identical whether or not the future exists
    pd.testing.assert_series_equal(full.iloc[199], cut.iloc[199], check_names=False)


def test_label_is_next_bar_and_not_overnight():
    p = build_panel(synth())
    p = p.sort_values(["ticker", "ts"])
    last_bar = p.groupby(["ticker", p.ts.dt.date])["ts"].transform("max") == p["ts"]
    assert p.loc[last_bar, "fwd_ret"].isna().all()


def test_target_is_market_neutral():
    p = build_panel(synth()).dropna(subset=["y"])
    assert abs(p.groupby("ts")["y"].mean().mean() - 0.5) < 0.1


def test_folds_never_overlap_train():
    ts = np.arange(5000)
    for cutoff, t0, t1 in make_folds(ts, 1000, 5, embargo=2):
        assert cutoff < t0 - 1 and t0 <= t1


def test_feature_columns_exist():
    p = build_panel(synth())
    assert set(feature_columns()) <= set(p.columns)
