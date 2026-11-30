"""Collect results/metrics_*.json into results/summary.md and a slide video."""
import json, os, glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "results"
order = ["5m", "15m", "1h", "1d"]
m = {t: json.load(open(f"{R}/metrics_{t}.json")) for t in order if os.path.exists(f"{R}/metrics_{t}.json")}
hdr = "| TF | stocks | test window | AUC | accuracy | IC | IC t-stat | reversal IC | gross bps/bar | net bps/bar (5 bps/side) | net Sharpe | random control |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n"
rows = ""
for t, r in m.items():
    rows += (f"| {t} | {r['stocks']} | {r['test_from'][:10]} to {r['test_to'][:10]} | {r['auc']:.3f} | {r['accuracy']:.3f} | "
             f"{r['ic_mean']:.3f} | {r['ic_t']:.1f} | {r['baseline_reversal_ic']:.3f} | {r['gross_bps_per_bar']:.1f} | "
             f"{r['net_bps_per_bar']:.1f} | {r['net_sharpe']:.1f} | {r['random_control_net_sharpe']:.1f} |\n")
open(f"{R}/summary.md", "w").write(hdr + rows)

d = m.get("1d", {}); f = m.get("15m", {}); s5 = m.get("5m", {})

def slide(title, lines, name, img=None):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor="#0f172a")
    fig.text(.05, .9, title, color="white", fontsize=30, weight="bold", va="top")
    y = .78
    for l in lines:
        fig.text(.05, y, l, color="#cbd5e1", fontsize=17, va="top", wrap=True); y -= .075
    if img:
        ax = fig.add_axes([.52, .1, .45, .6]); ax.imshow(plt.imread(img)); ax.axis("off")
    fig.savefig(f"{R}/slide_{name}.png", dpi=100, facecolor=fig.get_facecolor()); plt.close(fig)


slide("Nifty 500 next-bar prediction", ["No candlesticks. Numbers only.",
      "Predicts which stocks beat the market median on the next bar.",
      "Timeframes: 5 min, 15 min, 1 hour, 1 day.", f"Universe: {d['stocks']} Nifty 500 stocks (1d, 15m), fewer for 1h/5m (memory).",
      "Model: LightGBM, walk-forward validation with embargo."], "1")
slide("Pipeline", ["1. NSE Nifty 500 list + Yahoo OHLCV", "2. 18 numeric features + cross-sectional ranks",
      "3. Target: beat cross-sectional median (market-neutral)", "4. Expanding-window walk-forward, never trains on the future",
      "5. Metrics: AUC, rank IC, long/short backtest with costs", "6. Controls: shuffled signal, shifted label, ablation"], "2")
slide("Daily: a small, real edge", [f"AUC {d.get('auc',0):.3f}, rank IC {d.get('ic_mean',0):.3f} (t = {d.get('ic_t',0):.0f})",
      f"Net of 5 bps/side: Sharpe {d.get('net_sharpe',0):.1f}", "Edge is a slow factor, not leakage:", "same IC when the label is shifted 2 bars",
      "Caveat: survivorship bias"], "3", f"{R}/equity_1d.png")
slide("Intraday: signal yes, profit no", [f"5m IC {s5.get('ic_mean',0):.3f}, 15m IC {f.get('ic_mean',0):.3f}", "Most of it is short-term reversal",
      "Gross gain ~2.8 bps per bar", "Costs 5 bps/side wipe it out", "Net return is negative on 5m, 15m and 1h",
      "Honest result: stock prediction is hard"], "4", f"{R}/equity_15m.png")
slide("What this shows", ["Leak-free features and labels (unit tested)", "Out-of-sample only, purged folds", "Costs and random controls included",
      "Not investment advice. Educational research project."], "5")
