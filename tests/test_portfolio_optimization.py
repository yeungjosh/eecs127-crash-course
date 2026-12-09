"""Unit tests for PortfolioOptimizer (04-convex-optimization/examples)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cvxpy")

_PATH = (
    Path(__file__).resolve().parent.parent
    / "04-convex-optimization"
    / "examples"
    / "portfolio_optimization.py"
)
_spec = importlib.util.spec_from_file_location("portfolio_optimization", _PATH)
po = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(po)


@pytest.fixture(scope="module")
def optimizer():
    returns, names = po.generate_sample_returns(n_stocks=4, n_periods=500, seed=0)
    return po.PortfolioOptimizer(returns, names)


def test_sample_returns_shape_and_names():
    returns, names = po.generate_sample_returns(n_stocks=3, n_periods=50, seed=1)
    assert returns.shape == (50, 3)
    assert names == ["TECH", "FINANCE", "ENERGY"]


def test_sample_returns_deterministic():
    a, _ = po.generate_sample_returns(seed=7)
    b, _ = po.generate_sample_returns(seed=7)
    np.testing.assert_array_equal(a, b)


def test_default_stock_names():
    opt = po.PortfolioOptimizer(np.random.default_rng(0).normal(size=(30, 3)))
    assert opt.stock_names == ["Stock_0", "Stock_1", "Stock_2"]
    assert opt.cov_matrix.shape == (3, 3)


def test_min_variance_is_valid_long_only_portfolio(optimizer):
    w, risk = optimizer.optimize_min_variance()
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert w.min() >= -1e-6
    assert risk == pytest.approx(np.sqrt(w @ optimizer.cov_matrix @ w), rel=1e-4)


def test_min_variance_beats_every_single_stock(optimizer):
    _, risk = optimizer.optimize_min_variance()
    single_risks = np.sqrt(np.diag(optimizer.cov_matrix))
    assert risk <= single_risks.min() + 1e-9


def test_allowing_short_cannot_increase_min_variance(optimizer):
    _, long_only = optimizer.optimize_min_variance(allow_short=False)
    _, shorts = optimizer.optimize_min_variance(allow_short=True)
    assert shorts <= long_only + 1e-9


def test_optimize_meets_return_target(optimizer):
    w_min, _ = optimizer.optimize_min_variance()
    target = optimizer.mean_returns @ w_min
    target = (target + optimizer.mean_returns.max()) / 2
    w, risk = optimizer.optimize(target)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert w.min() >= -1e-6
    assert optimizer.mean_returns @ w >= target - 1e-8
    assert risk >= optimizer.optimize_min_variance()[1] - 1e-9


def test_optimize_infeasible_target_raises(optimizer):
    too_high = optimizer.mean_returns.max() + 1.0
    with pytest.raises(ValueError, match="Optimization failed"):
        optimizer.optimize(too_high, allow_short=False)


def test_efficient_frontier_risk_nondecreasing_in_return(optimizer):
    risks, rets = optimizer.efficient_frontier(n_points=10)
    assert len(risks) == len(rets) > 1
    order = np.argsort(rets)
    assert np.all(np.diff(risks[order]) >= -1e-6)


def test_max_sharpe_weights_valid(optimizer):
    w, sharpe = optimizer.optimize_max_sharpe(risk_free_rate=0.0)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert w.min() >= -1e-6
    assert np.isfinite(sharpe)
