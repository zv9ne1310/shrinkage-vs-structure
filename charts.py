"""Professional Plotly charts. Every function returns a go.Figure with a shared house style."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .backtest import BacktestResult
from .features import correlation_distance
from .metrics import drawdown, equity_curve
from .resampling import ResamplingResult

PALETTE = ["#1f4e79", "#e07b00", "#2a9d8f", "#c0392b", "#7d3c98", "#6c757d", "#b8860b",
           "#17a2b8", "#8e44ad", "#34495e"]
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#222")


def _style(fig: go.Figure, title: str, height: int = 450, yfmt: str | None = None) -> go.Figure:
    fig.update_layout(title=dict(text=f"<b>{title}</b>", x=0.01), template="plotly_white",
                      font=FONT, height=height, margin=dict(l=50, r=20, t=70, b=50),
                      legend=dict(orientation="h", y=-0.2), hovermode="x unified")
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    return fig


def _colors(names: list[str]) -> dict[str, str]:
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}


def fig_equity(results: dict[str, BacktestResult], log_scale: bool = True) -> go.Figure:
    col = _colors(list(results))
    fig = go.Figure()
    for nm, r in results.items():
        fig.add_scatter(x=r.returns.index, y=equity_curve(r.returns), name=nm,
                        line=dict(color=col[nm], width=2))
    if log_scale:
        fig.update_yaxes(type="log")
    return _style(fig, "Growth of $1 (net of costs)")


def fig_drawdown(results: dict[str, BacktestResult]) -> go.Figure:
    col = _colors(list(results))
    fig = go.Figure()
    for nm, r in results.items():
        fig.add_scatter(x=r.returns.index, y=drawdown(r.returns), name=nm,
                        line=dict(color=col[nm], width=1.5))
    return _style(fig, "Drawdowns", yfmt=".0%")


def fig_risk_return(table: pd.DataFrame) -> go.Figure:
    col = _colors(list(table.index))
    fig = go.Figure()
    for nm, row in table.iterrows():
        fig.add_scatter(x=[row["Volatility"]], y=[row["CAGR"]], mode="markers+text", text=[nm],
                        textposition="top center", name=nm,
                        marker=dict(size=14, color=col[nm]),
                        hovertemplate=f"{nm}<br>Vol %{{x:.1%}}<br>CAGR %{{y:.1%}}"
                                      f"<br>Sharpe {row['Sharpe']:.2f}<extra></extra>")
    fig.update_xaxes(title="Annualised volatility", tickformat=".0%")
    fig.update_yaxes(title="CAGR", tickformat=".0%")
    return _style(fig, "Risk vs. return", yfmt=".0%").update_layout(showlegend=False,
                                                                     hovermode="closest")


def fig_weights_area(res: BacktestResult, universe: dict[str, str] | None = None) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(res.weights.columns):
        fig.add_scatter(x=res.weights.index, y=res.weights[c], stackgroup="one", name=c,
                        line=dict(width=0.5, color=PALETTE[i % len(PALETTE)]),
                        hovertemplate=f"{c}: %{{y:.1%}}<extra></extra>")
    fig.update_yaxes(range=[0, 1])
    return _style(fig, f"Target weights over time: {res.name}", height=420, yfmt=".0%")


def fig_turnover(table: pd.DataFrame) -> go.Figure:
    t = table.sort_values("Annual Turnover")
    fig = go.Figure(go.Bar(x=t["Annual Turnover"], y=t.index, orientation="h",
                           marker_color="#1f4e79",
                           text=[f"{v:.0%}" for v in t["Annual Turnover"]], textposition="outside"))
    fig.update_xaxes(title="Annual turnover (traded notional / NAV)", tickformat=".0%")
    return _style(fig, "Turnover: how much each method trades", height=380).update_layout(
        hovermode="closest")


def fig_corr_heatmap(corr: pd.DataFrame) -> go.Figure:
    order = leaves_list(linkage(squareform(correlation_distance(corr), checks=False), "single"))
    c = corr.iloc[order, order]
    fig = go.Figure(go.Heatmap(z=c.to_numpy(), x=c.columns, y=c.index, zmin=-1, zmax=1,
                               colorscale="RdBu_r", colorbar=dict(title="ρ"),
                               text=np.round(c.to_numpy(), 2), texttemplate="%{text}"))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Correlation matrix (clustered order)", height=520).update_layout(
        hovermode="closest")


def fig_dendrogram(corr: pd.DataFrame) -> go.Figure:
    dist = correlation_distance(corr)
    fig = ff.create_dendrogram(corr.to_numpy(), labels=list(corr.columns),
                               distfun=lambda _x: squareform(dist, checks=False),
                               linkagefun=lambda d: linkage(d, "single"),
                               color_threshold=0.0)
    fig.update_traces(line=dict(color="#1f4e79", width=2))
    fig.update_yaxes(title="Correlation distance")
    return _style(fig, "HRP asset clusters (single linkage)", height=420).update_layout(
        hovermode="closest")


def fig_weight_dispersion(rs: ResamplingResult) -> go.Figure:
    d = rs.dispersion.sort_values()
    fig = go.Figure(go.Bar(x=d.values, y=d.index, orientation="h", marker_color="#c0392b",
                           text=[f"{v:.1%}" for v in d.values], textposition="outside"))
    fig.update_xaxes(title="Average std-dev of each asset's weight across resamples",
                     tickformat=".0%")
    return _style(fig, "Weight instability under estimation error", height=380).update_layout(
        hovermode="closest")


def fig_resampled_boxes(rs: ResamplingResult, method: str) -> go.Figure:
    w = rs.weights[method]
    fig = go.Figure()
    for i, t in enumerate(rs.tickers):
        fig.add_box(y=w[:, i], name=t, marker_color=PALETTE[i % len(PALETTE)], boxmean=True)
    fig.update_yaxes(title="Weight", tickformat=".0%")
    return _style(fig, f"Weight distribution across resamples: {method}", height=420).update_layout(
        showlegend=False, hovermode="closest")


def fig_frontier_cloud(rs: ResamplingResult, methods: list[str] | None = None) -> go.Figure:
    methods = methods or list(rs.risk_return)
    col = _colors(list(rs.risk_return))
    fig = go.Figure()
    for m in methods:
        a = rs.risk_return[m]
        fig.add_scatter(x=a[:, 0], y=a[:, 1], mode="markers", name=m,
                        marker=dict(size=6, opacity=0.45, color=col[m]))
    fig.update_xaxes(title="Volatility under true inputs", tickformat=".1%")
    fig.update_yaxes(title="Return under true inputs", tickformat=".1%")
    return _style(fig, "Resampled portfolios scatter in risk-return space").update_layout(
        hovermode="closest")
