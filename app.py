"""Streamlit dashboard:  streamlit run app.py"""
import json, os
import pandas as pd
import streamlit as st

R = "results"
TFS = ["5m", "15m", "1h", "1d"]
st.set_page_config(page_title="niftysignal", layout="wide")
st.title("niftysignal: chart-free Nifty 500 next-bar prediction")
st.caption("Numbers only, no candlesticks. Walk-forward validated. Research project, not investment advice.")

m = {t: json.load(open(f"{R}/metrics_{t}.json")) for t in TFS if os.path.exists(f"{R}/metrics_{t}.json")}
tab1, tab2, tab3, tab4 = st.tabs(["Results", "Equity curves", "What drives it", "Latest ranking"])

with tab1:
    df = pd.DataFrame(m).T[["stocks", "test_from", "test_to", "auc", "accuracy", "ic_mean", "ic_t",
                            "baseline_reversal_ic", "gross_bps_per_bar", "net_bps_per_bar", "net_sharpe",
                            "random_control_net_sharpe"]]
    st.dataframe(df.style.format({c: "{:.3f}" for c in ["auc", "accuracy", "ic_mean", "baseline_reversal_ic"]}
                                 | {c: "{:.1f}" for c in ["ic_t", "gross_bps_per_bar", "net_bps_per_bar",
                                                          "net_sharpe", "random_control_net_sharpe"]}))
    st.markdown("""
- **AUC 0.5** is a coin flip. **IC** is the rank correlation between score and next-bar excess return.
- Daily has a small real edge that survives 5 bps/side costs. Intraday has a statistical edge (mostly short-term reversal)
  that costs wipe out.
- Biases: today's index members only (survivorship), one historical path, short intraday history (60 days for 5m and 15m).
""")
    if os.path.exists(f"{R}/sanity_1d.json"):
        st.subheader("Sanity checks (daily, 100 stocks)")
        st.dataframe(pd.DataFrame(json.load(open(f"{R}/sanity_1d.json"))).T)

with tab2:
    tf = st.radio("Timeframe", list(m), horizontal=True, key="eq")
    st.image(f"{R}/equity_{tf}.png")

with tab3:
    tf = st.radio("Timeframe", list(m), horizontal=True, key="imp")
    st.image(f"{R}/importance_{tf}.png")

with tab4:
    st.write("Ranks stocks on the most recent bar with a model trained on all past bars. "
             "A score above 0.5 means the model expects the stock to beat the median stock on the next bar. "
             "Not a trade recommendation.")
    tf = st.selectbox("Timeframe", ["1d", "1h", "15m", "5m"], key="sig")
    n = st.slider("Stocks", 50, 200, 100, 50)
    top = st.slider("Show top/bottom", 5, 20, 10)
    if st.button("Compute ranking"):
        from niftysignal.pipeline import latest_signals
        with st.spinner("Training and scoring..."):
            out = latest_signals(tf, n, top)
        st.dataframe(out.reset_index(drop=True))
        st.caption(f"Most recent bar: {out['ts'].max()}")
