"""Feature engineering: returns and covariance/correlation estimators.

The central object of the project is the covariance matrix. Three estimators are provided:
  * sample_cov   - the raw estimate (noisy; what plain Markowitz trusts blindly)
  * shrunk_cov   - Ledoit-Wolf (analytic optimal) or manual shrinkage toward scaled identity
  * mp_clip_cov  - eigenvalue clipping using the Marchenko-Pastur noise bound
All covariances are annualised.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, ShrunkCovariance

TRADING_DAYS = 252


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns; the first (NaN) row is dropped."""
    rets = prices.pct_change().iloc[1:]
    if rets.isna().any().any():
        raise ValueError("NaNs in returns - prices must be cleaned first.")
    return rets


def sample_cov(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.cov() * TRADING_DAYS


def shrunk_cov(returns: pd.DataFrame, delta: float | None = None) -> pd.DataFrame:
    """Shrink toward a scaled identity. delta=None uses the Ledoit-Wolf optimal intensity."""
    x = returns.to_numpy()
    est = LedoitWolf().fit(x) if delta is None else ShrunkCovariance(shrinkage=delta).fit(x)
    return pd.DataFrame(est.covariance_ * TRADING_DAYS, index=returns.columns,
                        columns=returns.columns)


def shrinkage_intensity(returns: pd.DataFrame) -> float:
    """The Ledoit-Wolf optimal shrinkage intensity (0 = sample, 1 = fully structured)."""
    return float(LedoitWolf().fit(returns.to_numpy()).shrinkage_)


def mp_clip_cov(returns: pd.DataFrame) -> pd.DataFrame:
    """Replace eigenvalues below the Marchenko-Pastur upper edge by their average (trace kept)."""
    t, n = returns.shape
    sd = returns.std().to_numpy()
    corr = np.corrcoef(returns.to_numpy(), rowvar=False)
    vals, vecs = np.linalg.eigh(corr)
    lam_max = (1.0 + np.sqrt(n / t)) ** 2
    noise = vals < lam_max
    if noise.any() and not noise.all():
        vals = vals.copy()
        vals[noise] = vals[noise].mean()
    clean = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(clean))
    clean = clean / np.outer(d, d)
    cov = clean * np.outer(sd, sd) * TRADING_DAYS
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def cov_to_corr(cov: pd.DataFrame) -> pd.DataFrame:
    sd = np.sqrt(np.diag(cov.to_numpy()))
    corr = cov.to_numpy() / np.outer(sd, sd)
    return pd.DataFrame(np.clip(corr, -1.0, 1.0), index=cov.index, columns=cov.columns)


def correlation_distance(corr: pd.DataFrame) -> np.ndarray:
    """Lopez de Prado distance d = sqrt(0.5 (1 - rho)); zero diagonal, symmetric."""
    d = np.sqrt(0.5 * (1.0 - corr.to_numpy()))
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0.0)
    return d


def condition_number(cov: pd.DataFrame) -> float:
    """Ratio of largest to smallest eigenvalue; large = optimiser amplifies noise."""
    vals = np.linalg.eigvalsh(cov.to_numpy())
    return float(vals.max() / max(vals.min(), 1e-18))
