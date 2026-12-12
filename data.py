"""Data ingestion, cleaning and a synthetic fallback.

Order of preference (source="auto"): live yfinance download -> on-disk cache -> synthetic.
Whatever is used is reported back so the UI can label it honestly.
"""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PRICE_CACHE

log = logging.getLogger(__name__)

# (annual drift, annual vol) used only for the synthetic fallback.
_SYNTH_PARAMS = {
    "SPY": (0.09, 0.17), "EFA": (0.06, 0.18), "EEM": (0.06, 0.24), "IEF": (0.03, 0.07),
    "TLT": (0.035, 0.14), "LQD": (0.04, 0.08), "HYG": (0.05, 0.10), "GLD": (0.07, 0.16),
    "DBC": (0.01, 0.17), "VNQ": (0.07, 0.22),
}
# Loadings on (equity, rates, commodity) factors; the remainder is idiosyncratic.
_SYNTH_LOADINGS = {
    "SPY": (0.95, 0.0, 0.0), "EFA": (0.85, 0.0, 0.05), "EEM": (0.75, 0.0, 0.15),
    "IEF": (-0.1, 0.95, 0.0), "TLT": (-0.15, 0.95, 0.0), "LQD": (0.2, 0.75, 0.0),
    "HYG": (0.6, 0.25, 0.05), "GLD": (0.0, 0.3, 0.4), "DBC": (0.3, 0.0, 0.8),
    "VNQ": (0.65, 0.3, 0.0),
}


def make_synthetic_prices(tickers: list[str], start: str, end: str | None = None,
                          seed: int = 42) -> pd.DataFrame:
    """Factor-model fat-tailed prices. For offline demos/tests only - NOT real data."""
    end = end or date.today().isoformat()
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    n, t = len(tickers), len(idx)
    load = np.array([_SYNTH_LOADINGS.get(k, (0.5, 0.0, 0.0)) for k in tickers])
    idio = np.sqrt(np.clip(1.0 - (load ** 2).sum(axis=1), 0.05, None))
    factors = rng.standard_t(5, size=(t, 3)) / np.sqrt(5 / 3)
    noise = rng.standard_t(5, size=(t, n)) / np.sqrt(5 / 3)
    shocks = factors @ load.T + noise * idio
    mu = np.array([_SYNTH_PARAMS.get(k, (0.05, 0.15))[0] for k in tickers]) / 252
    vol = np.array([_SYNTH_PARAMS.get(k, (0.05, 0.15))[1] for k in tickers]) / np.sqrt(252)
    rets = mu + shocks * vol
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=tickers)


def _download_yfinance(tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so the app still runs without it

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data.")
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    return prices.reindex(columns=tickers)


def clean_prices(prices: pd.DataFrame, max_missing: float = 0.05,
                 ffill_limit: int = 5) -> pd.DataFrame:
    """Sort, de-duplicate, drop bad columns, forward-fill short gaps, drop leading NaNs."""
    px = prices.copy()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px = px[~px.index.duplicated(keep="last")].sort_index()
    px = px.where(px > 0)                                  # non-positive prices are errors
    px = px.dropna(axis=1, how="all")
    bad = [c for c in px.columns if px[c].isna().mean() > max_missing]
    if bad:
        log.warning("Dropping columns with >%.0f%% missing data: %s", max_missing * 100, bad)
        px = px.drop(columns=bad)
    px = px.ffill(limit=ffill_limit).dropna(how="any")     # common history only
    if px.shape[0] < 300 or px.shape[1] < 3:
        raise ValueError(f"Too little clean data after cleaning: shape={px.shape}.")
    return px


def load_prices(tickers: list[str], start: str, end: str | None = None,
                source: str = "auto", cache: Path = PRICE_CACHE) -> tuple[pd.DataFrame, str]:
    """Return (clean prices, label of the source actually used)."""
    if source not in {"auto", "live", "cache", "synthetic"}:
        raise ValueError(f"Unknown source '{source}'.")
    errors: list[str] = []

    if source in {"auto", "live"}:
        try:
            px = clean_prices(_download_yfinance(tickers, start, end))
            cache.parent.mkdir(parents=True, exist_ok=True)
            px.to_csv(cache)
            return px, "live (Yahoo Finance via yfinance)"
        except Exception as exc:  # network, schema or rate-limit problems
            errors.append(f"live: {exc}")
            log.warning("Live download failed: %s", exc)
            if source == "live":
                raise RuntimeError("; ".join(errors)) from exc

    if source in {"auto", "cache"} and cache.exists():
        try:
            px = pd.read_csv(cache, index_col=0, parse_dates=True)
            px = clean_prices(px.reindex(columns=[t for t in tickers if t in px.columns]))
            stamp = date.fromtimestamp(cache.stat().st_mtime).isoformat()
            return px.loc[start:], f"cached file (saved {stamp})"
        except Exception as exc:
            errors.append(f"cache: {exc}")
            log.warning("Cache read failed: %s", exc)
            if source == "cache":
                raise RuntimeError("; ".join(errors)) from exc

    if source == "cache":
        raise RuntimeError("No cache file found. Run once with source='live'.")
    if source == "auto":
        log.warning("Falling back to SYNTHETIC data (%s).", "; ".join(errors))
    return (clean_prices(make_synthetic_prices(tickers, start, end)),
            "SYNTHETIC demo data (not real market data)")
