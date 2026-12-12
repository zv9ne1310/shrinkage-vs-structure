"""Shrinkage vs. Structure - interactive research site (Streamlit).

Run locally / on Replit:  streamlit run app.py
"""
from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from quantalloc import charts
from quantalloc.allocators import build_allocators
from quantalloc.config import DEFAULT_START, DISCLAIMER, UNIVERSE, BacktestConfig
from quantalloc.features import condition_number, sample_cov, shrinkage_intensity, shrunk_cov
from quantalloc.pipeline import full_corr, run_pipeline
from quantalloc.resampling import run_resampling

logging.basicConfig(level=logging.WARNING)
st.set_page_config(page_title="Shrinkage vs. Structure", page_icon="📊", layout="wide")

PCT_COLS = ["CAGR", "Volatility", "Max Drawdown", "Annual Turnover", "Avg Monthly Weight Change",
            "Avg Max Weight"]
NUM_COLS = ["Sharpe", "Sortino", "Calmar", "Avg Effective N"]


@st.cache_data(show_spinner="Running walk-forward backtests…", ttl=6 * 3600)
def cached_run(lookback: int, cost: float, shrink: float | None, gamma: float, cap: float,
               start: str, source: str, methods: tuple[str, ...]):
    cfg = BacktestConfig(lookback_days=lookback, cost_bps=cost, shrinkage=shrink,
                         mv_risk_aversion=gamma, max_weight=cap)
    return run_pipeline(cfg, start, source, list(methods))


@st.cache_data(show_spinner="Running resampling experiment…")
def cached_resample(lookback: int, cost: float, shrink: float | None, gamma: float, cap: float,
                    start: str, source: str, n_sims: int):
    out = cached_run(lookback, cost, shrink, gamma, cap, start, source,
                     tuple(build_allocators(BacktestConfig())))
    cfg = out.cfg
    return run_resampling(out.returns.iloc[-cfg.lookback_days:], build_allocators(cfg),
                          n_sims=n_sims)


def style_table(t: pd.DataFrame):
    fmt = {c: "{:.1%}" for c in PCT_COLS if c in t} | {c: "{:.2f}" for c in NUM_COLS if c in t}
    return t.drop(columns=["Failed Rebalances"], errors="ignore").style.format(fmt)


# ------------------------------- Sidebar -------------------------------
st.sidebar.header("Experiment settings")
source = st.sidebar.selectbox("Data source", ["auto", "live", "cache", "synthetic"],
                              help="auto = live, then cache, then synthetic demo data.")
start = st.sidebar.text_input("Start date (YYYY-MM-DD)", DEFAULT_START)
lookback_years = st.sidebar.slider("Estimation window (years)", 1.0, 5.0, 3.0, 0.5)
cost = st.sidebar.slider("Transaction cost (bps per unit traded)", 0.0, 50.0, 10.0, 1.0)
auto_shrink = st.sidebar.checkbox("Ledoit-Wolf automatic shrinkage", value=True)
manual = None if auto_shrink else st.sidebar.slider("Manual shrinkage δ", 0.0, 1.0, 0.3, 0.05)
gamma = st.sidebar.slider("Mean-variance risk aversion (γ)", 1.0, 20.0, 5.0, 0.5)
cap = st.sidebar.slider("Max weight per asset", 0.10, 1.0, 1.0, 0.05)
all_methods = list(build_allocators(BacktestConfig()))
methods = st.sidebar.multiselect("Methods", all_methods, default=all_methods)

# ------------------------------- Header --------------------------------
st.title("Shrinkage vs. Structure")
st.caption("Does the 'mathematically optimal' portfolio beat simple methods out-of-sample? "
           "Seven allocation methods, tested walk-forward on 10 asset-class ETFs.")

if not methods:
    st.warning("Select at least one method in the sidebar.")
    st.stop()

try:
    out = cached_run(int(lookback_years * 252), cost, manual, gamma, cap, start, source,
                     tuple(methods))
except Exception as exc:
    st.error(f"Could not run the experiment: {exc}")
    st.stop()

if out.source.startswith("SYNTHETIC"):
    st.warning("⚠️ Showing SYNTHETIC demo data (live data was unavailable). Results are not "
               "real market results.")
else:
    st.info(f"Data: {out.source}. Sample: {out.returns.index[0]:%b %Y} to "
            f"{out.returns.index[-1]:%b %Y}.")

tab_over, tab_perf, tab_w, tab_est, tab_about = st.tabs(
    ["Overview", "Performance", "Weights & clusters", "Estimation error", "Method & data"])

# ------------------------------- Overview ------------------------------
with tab_over:
    t = out.table
    best = t["Sharpe"].idxmax()
    lowest_turn = t["Annual Turnover"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Highest Sharpe", best, f"{t.loc[best, 'Sharpe']:.2f}")
    c2.metric("Lowest turnover", lowest_turn, f"{t.loc[lowest_turn, 'Annual Turnover']:.0%}/yr")
    c3.metric("Backtest length", f"{len(out.returns) / 252:.1f} yrs")
    st.dataframe(style_table(t), width="stretch")
    st.plotly_chart(charts.fig_equity(out.results), width="stretch")

# ------------------------------- Performance ---------------------------
with tab_perf:
    a, b = st.columns(2)
    a.plotly_chart(charts.fig_risk_return(out.table), width="stretch")
    b.plotly_chart(charts.fig_turnover(out.table), width="stretch")
    st.plotly_chart(charts.fig_drawdown(out.results), width="stretch")
    st.download_button("Download metrics (CSV)", out.table.to_csv().encode(),
                       "metrics.csv", "text/csv")

# ------------------------------- Weights -------------------------------
with tab_w:
    pick = st.selectbox("Show weights for", list(out.results))
    st.plotly_chart(charts.fig_weights_area(out.results[pick]), width="stretch")
    corr = full_corr(out.returns)
    a, b = st.columns(2)
    a.plotly_chart(charts.fig_dendrogram(corr), width="stretch")
    b.plotly_chart(charts.fig_corr_heatmap(corr), width="stretch")

# ------------------------------- Estimation error ----------------------
with tab_est:
    st.markdown("Treat the latest estimation window as 'the truth', simulate many alternative "
                "histories from it, and re-run each method. **Stable methods give similar "
                "weights every time; unstable ones are trading on noise.**")
    win = out.returns.iloc[-out.cfg.lookback_days:]
    s_cov, l_cov = sample_cov(win), shrunk_cov(win, out.cfg.shrinkage)
    m1, m2, m3 = st.columns(3)
    m1.metric("Ledoit-Wolf shrinkage intensity", f"{shrinkage_intensity(win):.1%}")
    m2.metric("Covariance condition no. (sample)", f"{condition_number(s_cov):,.0f}")
    m3.metric("Covariance condition no. (shrunk)", f"{condition_number(l_cov):,.0f}")
    n_sims = st.slider("Number of resamples", 50, 500, 200, 50)
    if st.button("Run resampling experiment", type="primary"):
        try:
            st.session_state["rs"] = cached_resample(
                int(lookback_years * 252), cost, manual, gamma, cap, start, source, n_sims)
        except Exception as exc:
            st.error(f"Resampling failed: {exc}")
    rs = st.session_state.get("rs")
    if rs is not None:
        st.plotly_chart(charts.fig_weight_dispersion(rs), width="stretch")
        m = st.selectbox("Inspect weight spread for", list(rs.weights),
                         index=min(3, len(rs.weights) - 1))
        st.plotly_chart(charts.fig_resampled_boxes(rs, m), width="stretch")
        st.plotly_chart(charts.fig_frontier_cloud(rs), width="stretch")
        st.subheader("Michaud resampled mean-variance weights (average over resamples)")
        st.dataframe(rs.resampled_weights.rename("Weight").to_frame().style.format("{:.1%}"))

# ------------------------------- About ---------------------------------
with tab_about:
    st.markdown("""
**Method.** At each month-end, every allocator sees only the trailing window of returns,
sets target weights, and holds them until the next month-end (weights drift with prices).
Costs are charged on traded notional. No future data is used (no look-ahead).

| Method | Idea |
|---|---|
| Equal Weight | Same amount in everything |
| Inverse Volatility | More in calmer assets |
| Minimum Variance | Lowest-risk mix (long-only) |
| Mean-Variance (Sample) | Markowitz using raw historical estimates |
| Mean-Variance (Ledoit-Wolf) | Markowitz with a shrunk covariance matrix |
| Risk Parity | Each asset contributes equal risk |
| HRP | Cluster similar assets, split risk down the tree (no matrix inversion) |
""")
    st.markdown("**Universe**")
    st.dataframe(pd.Series(UNIVERSE, name="Exposure").to_frame(), width="stretch")
    st.caption(DISCLAIMER)
