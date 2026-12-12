"""Central configuration: universe, paths and backtest parameters.

Everything tunable lives here so the app, CLI and tests share one source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DOCS_DIR = ROOT / "docs"
PRICE_CACHE = DATA_DIR / "prices.csv"

# Ten liquid ETFs, one per major asset-class exposure.
UNIVERSE: dict[str, str] = {
    "SPY": "US Equities",
    "EFA": "Developed ex-US Equities",
    "EEM": "Emerging Market Equities",
    "IEF": "US Treasuries (7-10Y)",
    "TLT": "US Treasuries (20Y+)",
    "LQD": "US Investment-Grade Credit",
    "HYG": "US High-Yield Credit",
    "GLD": "Gold",
    "DBC": "Broad Commodities",
    "VNQ": "US Real Estate (REITs)",
}

DEFAULT_START = "2007-06-01"  # HYG and DBC both trade from 2007 or earlier

DISCLAIMER = (
    "General information only. Results are based on historical data, are hypothetical, "
    "exclude tax and real-world frictions beyond the stated cost assumption, and are not "
    "financial advice. Past performance does not predict future results."
)


@dataclass(frozen=True)
class BacktestConfig:
    """Parameters for the walk-forward backtest."""

    lookback_days: int = 756          # ~3 years of trading days used to estimate inputs
    cost_bps: float = 10.0            # cost per unit of traded notional, in basis points
    trading_days: int = 252
    rf_annual: float = 0.0            # risk-free rate for Sharpe/Sortino (annual)
    mv_risk_aversion: float = 5.0     # gamma in max  mu'w - (gamma/2) w'Sigma w
    shrinkage: float | None = None    # None = Ledoit-Wolf (auto); else manual delta in [0, 1]
    max_weight: float = 1.0           # long-only cap per asset (1.0 = uncapped)

    def validate(self) -> None:
        if self.lookback_days < 60:
            raise ValueError("lookback_days must be at least 60.")
        if self.cost_bps < 0:
            raise ValueError("cost_bps cannot be negative.")
        if self.shrinkage is not None and not 0.0 <= self.shrinkage <= 1.0:
            raise ValueError("shrinkage must be None or within [0, 1].")
        if not 0.0 < self.max_weight <= 1.0:
            raise ValueError("max_weight must be in (0, 1].")
