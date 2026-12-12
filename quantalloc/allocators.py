"""The seven allocation methods. Each takes a window of past returns, returns long-only weights.

Contract: Allocator = Callable[[pd.DataFrame], pd.Series]; weights sum to 1 and are >= 0.
Only the supplied window is used, which is what guarantees no look-ahead bias.
"""
from __future__ import annotations

import logging
from functools import partial
from typing import Callable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from .config import BacktestConfig
from .features import (TRADING_DAYS, correlation_distance, cov_to_corr, sample_cov,
                       shrunk_cov)

log = logging.getLogger(__name__)
Allocator = Callable[[pd.DataFrame], pd.Series]
CovFn = Callable[[pd.DataFrame], pd.DataFrame]


class OptimizationError(RuntimeError):
    """Raised when a numerical optimiser fails to converge."""


def _finalise(w: np.ndarray, cols: pd.Index, max_weight: float = 1.0) -> pd.Series:
    """Clean numerical dust, renormalise, and (optionally) enforce a per-asset cap."""
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    if not np.isfinite(w).all() or w.sum() <= 0:
        raise OptimizationError("Non-finite or empty weight vector.")
    w = w / w.sum()
    w[w < 1e-6] = 0.0
    return pd.Series(w / w.sum(), index=cols)


def _solve(objective, jac, n: int, max_weight: float) -> np.ndarray:
    """Long-only, fully-invested SLSQP solve with a per-asset cap."""
    cap = max(max_weight, 1.0 / n + 1e-9)
    res = minimize(objective, np.full(n, 1.0 / n), jac=jac, method="SLSQP",
                   bounds=[(0.0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                 "jac": lambda w: np.ones_like(w)}],
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise OptimizationError(res.message)
    return res.x


def equal_weight(returns: pd.DataFrame, **_) -> pd.Series:
    n = returns.shape[1]
    return pd.Series(np.full(n, 1.0 / n), index=returns.columns)


def inverse_volatility(returns: pd.DataFrame, **_) -> pd.Series:
    inv = 1.0 / returns.std().to_numpy()
    return _finalise(inv, returns.columns)


def min_variance(returns: pd.DataFrame, cov_fn: CovFn = sample_cov,
                 max_weight: float = 1.0) -> pd.Series:
    s = cov_fn(returns).to_numpy()
    w = _solve(lambda x: x @ s @ x, lambda x: 2 * s @ x, s.shape[0], max_weight)
    return _finalise(w, returns.columns)


def mean_variance(returns: pd.DataFrame, cov_fn: CovFn = sample_cov,
                  risk_aversion: float = 5.0, max_weight: float = 1.0) -> pd.Series:
    """Maximise  mu'w - (gamma/2) w'Sigma w  using raw historical mean returns."""
    s = cov_fn(returns).to_numpy()
    mu = returns.mean().to_numpy() * TRADING_DAYS
    w = _solve(lambda x: -(mu @ x) + 0.5 * risk_aversion * x @ s @ x,
               lambda x: -mu + risk_aversion * s @ x, s.shape[0], max_weight)
    return _finalise(w, returns.columns)


def risk_parity(returns: pd.DataFrame, cov_fn: CovFn = sample_cov, **_) -> pd.Series:
    """Equal risk contribution via the convex form  min 0.5 w'Sw - (1/n) sum(log w)."""
    s = cov_fn(returns).to_numpy()
    n = s.shape[0]
    s = s / np.trace(s) * n                                # scale-free; solution is rescaled
    res = minimize(lambda x: 0.5 * x @ s @ x - np.log(x).sum() / n,
                   np.full(n, 1.0), jac=lambda x: s @ x - 1.0 / (n * x),
                   method="L-BFGS-B", bounds=[(1e-8, None)] * n)
    if not res.success:
        raise OptimizationError(res.message)
    return _finalise(res.x, returns.columns)


def _cluster_var(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    ivp = 1.0 / np.diag(sub)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def hrp(returns: pd.DataFrame, cov_fn: CovFn = sample_cov, **_) -> pd.Series:
    """Hierarchical Risk Parity (Lopez de Prado, 2016): cluster -> order -> recursive bisection.

    No matrix inversion is needed, which is why it is stable when the covariance is noisy.
    """
    cov = cov_fn(returns)
    corr = cov_to_corr(cov)
    link = linkage(squareform(correlation_distance(corr), checks=False), method="single")
    order = [int(i) for i in leaves_list(link)]            # quasi-diagonalised ordering
    c = cov.to_numpy()
    w = np.ones(c.shape[0])
    clusters = [order]
    while clusters:
        clusters = [half for cl in clusters if len(cl) > 1
                    for half in (cl[: len(cl) // 2], cl[len(cl) // 2:])]
        for k in range(0, len(clusters), 2):
            left, right = clusters[k], clusters[k + 1]
            v_l, v_r = _cluster_var(c, left), _cluster_var(c, right)
            alpha = 1.0 - v_l / (v_l + v_r)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
    return _finalise(w, returns.columns)


def build_allocators(cfg: BacktestConfig) -> dict[str, Allocator]:
    """Registry of the seven methods, wired to the config (shrinkage, risk aversion, caps)."""
    lw = partial(shrunk_cov, delta=cfg.shrinkage)
    cap = cfg.max_weight
    return {
        "Equal Weight": equal_weight,
        "Inverse Volatility": inverse_volatility,
        "Minimum Variance": partial(min_variance, max_weight=cap),
        "Mean-Variance (Sample)": partial(mean_variance, risk_aversion=cfg.mv_risk_aversion,
                                          max_weight=cap),
        "Mean-Variance (Ledoit-Wolf)": partial(mean_variance, cov_fn=lw,
                                               risk_aversion=cfg.mv_risk_aversion,
                                               max_weight=cap),
        "Risk Parity": risk_parity,
        "HRP": hrp,
    }
