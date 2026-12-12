"""End-to-end orchestration shared by the Streamlit app and the CLI."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from . import charts
from .allocators import build_allocators
from .backtest import BacktestResult, run_all
from .config import UNIVERSE, BacktestConfig
from .data import load_prices
from .features import compute_returns, cov_to_corr, sample_cov
from .metrics import summary_table

log = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    prices: pd.DataFrame
    returns: pd.DataFrame
    results: dict[str, BacktestResult]
    table: pd.DataFrame
    source: str
    cfg: BacktestConfig


def run_pipeline(cfg: BacktestConfig, start: str, source: str = "auto",
                 methods: list[str] | None = None) -> PipelineOutput:
    cfg.validate()
    prices, label = load_prices(list(UNIVERSE), start, source=source)
    returns = compute_returns(prices)
    allocators = build_allocators(cfg)
    if methods:
        allocators = {k: v for k, v in allocators.items() if k in methods}
    if not allocators:
        raise ValueError("No valid methods selected.")
    results = run_all(returns, allocators, cfg)
    return PipelineOutput(prices, returns, results, summary_table(results, cfg), label, cfg)


def full_corr(returns: pd.DataFrame) -> pd.DataFrame:
    return cov_to_corr(sample_cov(returns))
