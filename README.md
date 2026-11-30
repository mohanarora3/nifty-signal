# niftysignal: chart-free next-bar prediction for Nifty 500 stocks

The brief: predict stocks in the live market without looking at candlesticks or indicator charts, starting with
5-minute, 15-minute, 1-hour and 1-day bars. This project does that with numbers only and then checks, honestly,
whether the prediction is worth anything after costs.

## What it does
- Pulls the official Nifty 500 list from NSE and OHLCV bars from Yahoo Finance (5m/15m: last 60 days, 1h: 2 years, 1d: 10 years).
- Builds 18 numeric features per stock (multi-lag returns, realised and Parkinson volatility, RSI, MACD histogram,
  Bollinger z-score, volume shock, illiquidity, candle shape, distance to range high/low) plus the **cross-sectional rank**
  of each, and time of day / weekday.
- Target: does the stock **beat the cross-sectional median** on the next bar? This is market-neutral, so the model
  cannot win by just guessing "market goes up".
- Model: LightGBM, one pooled model per timeframe.
- Validation: **expanding-window walk-forward** with an embargo. The model never sees the future. 5 to 6 folds.
- Metrics: AUC, accuracy, rank information coefficient (IC) per timestamp, and a long top-decile / short bottom-decile backtest
  with 5 bps per side cost on turnover.
- Controls: shuffled-signal backtest, naive reversal and momentum baselines, a shifted-label test, a feature ablation.

## Results (full Nifty 500 run on 30 Nov 2026)
Universe size per timeframe is limited by the 2 GB machine this was run on: 1d 499 and 15m 497 stocks, 1h 234, 5m 197
(the list is taken in NSE order; a few symbols return no Yahoo data). An earlier 100-stock run gave similar numbers (1d IC 0.048, intraday net negative).

| TF | stocks | test window | AUC | accuracy | IC | IC t-stat | reversal IC | gross bps/bar | net bps/bar (5 bps/side) | net Sharpe | random control |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5m | 197 | 2026-09-30 to 2026-11-30 | 0.572 | 0.550 | 0.128 | 72.1 | 0.084 | 2.9 | -5.7 | -197.7 | -358.4 |
| 15m | 497 | 2026-10-08 to 2026-11-30 | 0.544 | 0.529 | 0.073 | 26.4 | 0.041 | 2.6 | -5.7 | -91.6 | -207.1 |
| 1h | 234 | 2024-12-23 to 2026-11-30 | 0.539 | 0.525 | 0.064 | 31.6 | 0.025 | 2.5 | -5.3 | -19.7 | -42.0 |
| 1d | 499 | 2020-12-16 to 2026-11-27 | 0.534 | 0.523 | 0.065 | 23.0 | 0.015 | 14.8 | 9.1 | 3.1 | -6.4 |

IC = average per-bar Spearman correlation between predicted score and next-bar excess return. AUC 0.5 = coin flip.

### How to read this
- **Daily (1d)**: small but consistent edge (IC 0.065, t = 23). Net of costs Sharpe is about 3 over 2020 to 2026.
  Sanity checks (`experiments/sanity_checks.py`, run on the 100-stock set) show the IC is almost unchanged when the label is shifted by 2 bars
  (0.044 vs 0.047 baseline) or when volatility/illiquidity levels are removed (0.043). So it is a slow factor, not look-ahead leakage.
  **Biases still in it**: the universe is today's Nifty 500 members (survivorship), and the Sharpe is from one
  historical path, and a Sharpe this high on a simple model is more likely to reflect that survivorship and the
  low-volatility tilt than a durable edge. Treat it as research, not a strategy.
- **Intraday (5m, 15m, 1h)**: the model ranks stocks better than chance (AUC up to 0.57, IC up to 0.128) but a lot of that is
  short-term reversal, which is partly bid-ask bounce in closing prints. The gross gain is about 2.5 to 3 bps per bar, and
  5 bps per side costs wipe it out. Net returns are negative. Lower-turnover signals and real execution data would be the next step.
- Intraday windows are short (60 days for 5m/15m), so those numbers are noisy.
- Shorting is only intraday in Indian cash equity; the long/short book is a research device.

## Run it
```
pip install -r requirements.txt
python run.py backtest --stocks 100 --tf 5m 15m 1h 1d   # writes results/
python run.py signals  --stocks 100 --tf 15m            # latest ranked picks: top 10 / bottom 10
streamlit run app.py                                     # dashboard
python make_report.py                                    # summary table + slides
pytest -q                                                # leak and fold tests
```
`--stocks 500` runs the full index (needs more than 2 GB RAM for 1h and 5m; Yahoo may rate-limit). Long runs resume fold by fold from `data/`.

## Layout
- `niftysignal/data.py` universe + cached downloads
- `niftysignal/features.py` numeric features, cross-sectional ranks, labels
- `niftysignal/model.py` walk-forward LightGBM
- `niftysignal/backtest.py` IC and cost-aware long/short
- `app.py` Streamlit dashboard: results, equity curves, feature importance, live ranking
- `tests/` features use only past bars, labels do not cross days, folds never overlap
- `results/` metrics, equity curves, feature importances, slides, `demo.mp4`

Not investment advice. Educational research project.
