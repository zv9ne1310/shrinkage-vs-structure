"""Walk-forward backtest with drifting weights and proportional transaction costs.

At each month-end the allocator sees ONLY the trailing `lookback_days` of returns, sets
target weights, and those weights are held (drifting with prices) until the next month-end.
Costs = traded notional x cost_bps, deducted on the first day of each holding period.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .allocators import Allocator
from .config import BacktestConfig

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    name: str
    returns: pd.Series        # daily net-of-cost portfolio returns
    weights: pd.DataFrame     # target weights per rebalance date
    turnover: pd.Series       # traded notional per rebalance (sum |w_target - w_drifted|)
    failures: int = 0         # rebalances where the allocator failed and we fell back


def rebalance_positions(index: pd.DatetimeIndex, lookback: int) -> np.ndarray:
    """Integer positions of each month's last trading day that have a full lookback window."""
    pos = pd.Series(np.arange(len(index)), index=index)
    last = pos.groupby([index.year, index.month]).max().to_numpy()
    return last[last >= lookback - 1]


def run_backtest(returns: pd.DataFrame, allocator: Allocator, name: str,
                 cfg: BacktestConfig) -> BacktestResult:
    cfg.validate()
    n = len(returns)
    pos = rebalance_positions(returns.index, cfg.lookback_days)
    if len(pos) < 3:
        raise ValueError("Not enough history for this lookback; shorten it or extend the data.")

    rets = returns.to_numpy()
    cost = cfg.cost_bps / 1e4
    port_parts: list[np.ndarray] = []
    idx_parts: list[pd.DatetimeIndex] = []
    wts, dates, turns = [], [], []
    drifted: np.ndarray | None = None
    prev: np.ndarray | None = None
    failures = 0

    for k, i in enumerate(pos):
        j = pos[k + 1] if k + 1 < len(pos) else n - 1
        if j <= i:
            break
        window = returns.iloc[i - cfg.lookback_days + 1: i + 1]     # data up to and incl. day i
        try:
            w = allocator(window).to_numpy()
            if not (np.isfinite(w).all() and abs(w.sum() - 1) < 1e-6 and (w >= -1e-9).all()):
                raise ValueError("Invalid weights returned.")
        except Exception as exc:                                    # keep the backtest alive
            failures += 1
            log.warning("%s failed on %s (%s); holding previous weights.",
                        name, returns.index[i].date(), exc)
            w = prev if prev is not None else np.full(rets.shape[1], 1.0 / rets.shape[1])

        growth = np.cumprod(1.0 + rets[i + 1: j + 1], axis=0)       # asset growth in the period
        value = growth @ w
        port = np.empty(len(value))
        port[0] = value[0] - 1.0
        port[1:] = value[1:] / value[:-1] - 1.0

        trade = np.abs(w - drifted).sum() if drifted is not None else np.abs(w).sum()
        port[0] -= trade * cost

        port_parts.append(port)
        idx_parts.append(returns.index[i + 1: j + 1])
        wts.append(w)
        dates.append(returns.index[i])
        turns.append(trade)
        drifted = w * growth[-1] / value[-1]
        prev = w

    return BacktestResult(
        name=name,
        returns=pd.Series(np.concatenate(port_parts), index=idx_parts[0].append(idx_parts[1:]),
                          name=name),
        weights=pd.DataFrame(wts, index=pd.DatetimeIndex(dates), columns=returns.columns),
        turnover=pd.Series(turns, index=pd.DatetimeIndex(dates), name=name),
        failures=failures,
    )


def run_all(returns: pd.DataFrame, allocators: dict[str, Allocator],
            cfg: BacktestConfig) -> dict[str, BacktestResult]:
    """Run every allocator on a common date range (aligned to the first rebalance)."""
    out = {nm: run_backtest(returns, fn, nm, cfg) for nm, fn in allocators.items()}
    return out
