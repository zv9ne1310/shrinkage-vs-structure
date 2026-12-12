"""Unit tests: validity of weights, no look-ahead bias, estimator behaviour."""
import numpy as np
import pandas as pd
import pytest

from quantalloc.allocators import build_allocators
from quantalloc.backtest import run_backtest
from quantalloc.config import UNIVERSE, BacktestConfig
from quantalloc.data import clean_prices, make_synthetic_prices
from quantalloc.features import (compute_returns, condition_number, mp_clip_cov, sample_cov,
                                 shrunk_cov)

CFG = BacktestConfig(lookback_days=252)


@pytest.fixture(scope="module")
def rets():
    px = clean_prices(make_synthetic_prices(list(UNIVERSE), "2015-01-01", "2019-12-31"))
    return compute_returns(px)


@pytest.mark.parametrize("name", list(build_allocators(CFG)))
def test_weights_valid(rets, name):
    w = build_allocators(CFG)[name](rets.iloc[:500])
    assert abs(w.sum() - 1) < 1e-8
    assert (w >= 0).all()


def test_no_lookahead(rets):
    """Changing future returns must not alter results already earned."""
    cut = rets.index[700]
    a = rets.loc[:cut]
    b = rets.copy()
    b.loc[b.index > cut] *= -1.0          # wreck the future
    alloc = build_allocators(CFG)["HRP"]
    ra = run_backtest(a, alloc, "HRP", CFG).returns
    rb = run_backtest(b, alloc, "HRP", CFG).returns
    common = ra.index.intersection(rb.index)
    np.testing.assert_allclose(ra.loc[common], rb.loc[common], atol=1e-12)


def test_costs_reduce_returns(rets):
    alloc = build_allocators(CFG)["Equal Weight"]
    free = run_backtest(rets, alloc, "EW", BacktestConfig(lookback_days=252, cost_bps=0))
    costly = run_backtest(rets, alloc, "EW", BacktestConfig(lookback_days=252, cost_bps=50))
    assert costly.returns.sum() < free.returns.sum()


def test_shrinkage_improves_conditioning(rets):
    w = rets.iloc[:120]
    assert condition_number(shrunk_cov(w)) <= condition_number(sample_cov(w))


def test_mp_clip_preserves_diagonal(rets):
    w = rets.iloc[:300]
    np.testing.assert_allclose(np.diag(mp_clip_cov(w)), np.diag(w.cov() * 252), rtol=1e-6)


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        BacktestConfig(shrinkage=2.0).validate()


def test_clean_prices_rejects_tiny_input():
    with pytest.raises(ValueError):
        clean_prices(pd.DataFrame({"A": [1.0, 2.0]}, index=pd.date_range("2020", periods=2)))
