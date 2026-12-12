"""Performance and stability metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import BacktestResult
from .config import BacktestConfig


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    eq = equity_curve(returns)
    return eq / eq.cummax() - 1.0


def summarise(res: BacktestResult, cfg: BacktestConfig) -> dict[str, float]:
    r = res.returns
    td = cfg.trading_days
    years = len(r) / td
    growth = float(equity_curve(r).iloc[-1])
    cagr = growth ** (1 / years) - 1 if growth > 0 else -1.0
    vol = float(r.std() * np.sqrt(td))
    rf_d = cfg.rf_annual / td
    excess = r - rf_d
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)) * np.sqrt(td)
    mdd = float(drawdown(r).min())
    w = res.weights.to_numpy()
    w_change = res.weights.diff().abs().sum(axis=1).iloc[1:]
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": float(excess.mean() * td / vol) if vol > 0 else np.nan,
        "Sortino": float(excess.mean() * td / downside) if downside > 0 else np.nan,
        "Max Drawdown": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "Annual Turnover": float(res.turnover.sum() / years),
        "Avg Monthly Weight Change": float(w_change.mean()),
        "Avg Effective N": float(np.mean(1.0 / (w ** 2).sum(axis=1))),
        "Avg Max Weight": float(w.max(axis=1).mean()),
        "Failed Rebalances": float(res.failures),
    }


def summary_table(results: dict[str, BacktestResult], cfg: BacktestConfig) -> pd.DataFrame:
    return pd.DataFrame({k: summarise(v, cfg) for k, v in results.items()}).T
