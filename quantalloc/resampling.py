"""Michaud-style resampling experiment: how unstable are 'optimal' weights?

Take ONE estimation window as if it were the truth (mu, Sigma). Draw many synthetic histories
of the same length from it, re-run each allocator on every draw, and measure how much the
weights move. A method whose weights jump around is trading on noise.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .allocators import Allocator
from .features import TRADING_DAYS

log = logging.getLogger(__name__)


@dataclass
class ResamplingResult:
    weights: dict[str, np.ndarray]     # method -> (n_sims, n_assets)
    dispersion: pd.Series              # mean cross-sim std of weights, per method
    risk_return: dict[str, np.ndarray]  # method -> (n_sims, 2) [vol, return] under the TRUE inputs
    true_mu: pd.Series
    true_cov: pd.DataFrame
    resampled_weights: pd.Series       # Michaud average of sample mean-variance weights
    tickers: list[str]


def run_resampling(window: pd.DataFrame, allocators: dict[str, Allocator],
                   mv_key: str = "Mean-Variance (Sample)", n_sims: int = 200,
                   seed: int = 0) -> ResamplingResult:
    if n_sims < 10:
        raise ValueError("n_sims should be at least 10.")
    rng = np.random.default_rng(seed)
    t, n = window.shape
    mu_d = window.mean().to_numpy()
    cov_d = window.cov().to_numpy()
    true_mu = pd.Series(mu_d * TRADING_DAYS, index=window.columns)
    true_cov = pd.DataFrame(cov_d * TRADING_DAYS, index=window.columns, columns=window.columns)

    store: dict[str, list[np.ndarray]] = {k: [] for k in allocators}
    for s in range(n_sims):
        sim = pd.DataFrame(rng.multivariate_normal(mu_d, cov_d, size=t), columns=window.columns)
        for name, fn in allocators.items():
            try:
                store[name].append(fn(sim).to_numpy())
            except Exception as exc:
                log.warning("Resample %d: %s failed (%s)", s, name, exc)

    weights = {k: np.vstack(v) for k, v in store.items() if v}
    if not weights:
        raise RuntimeError("All resampling runs failed.")
    disp = pd.Series({k: float(w.std(axis=0).mean()) for k, w in weights.items()})
    rr = {}
    for k, w in weights.items():
        ret = w @ true_mu.to_numpy()
        vol = np.sqrt(np.einsum("ij,jk,ik->i", w, true_cov.to_numpy(), w))
        rr[k] = np.column_stack([vol, ret])
    mv = weights.get(mv_key)
    resampled = pd.Series(mv.mean(axis=0) if mv is not None else np.nan, index=window.columns)
    return ResamplingResult(weights, disp, rr, true_mu, true_cov, resampled,
                            list(window.columns))
