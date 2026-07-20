"""
test_summary_stats.py
=====================
pytest tests for src/summary_stats.py.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from src.summary_stats import (
    compute_log_returns,
    compute_asset_stats,
    build_table5,
    compare_to_paper,
    stats_from_params,
    PAPER_TABLE5,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_lognormal_series(mu: float, sigma: float, n: int, seed: int = 42) -> pd.Series:
    """Build a synthetic price series with known log-return parameters."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(mu, sigma, n)
    prices = np.exp(np.cumsum(np.concatenate([[0.0], returns])))
    dates = pd.date_range("2016-01-01", periods=n + 1, freq="B")
    return pd.Series(prices, index=dates)


# ---------------------------------------------------------------------------
# compute_log_returns tests
# ---------------------------------------------------------------------------

class TestComputeLogReturns:
    def test_length(self):
        """n price points → n-1 log-returns."""
        prices = pd.Series([100.0, 105.0, 102.0, 110.0],
                           index=pd.date_range("2020-01-01", periods=4))
        ret = compute_log_returns(prices)
        assert len(ret) == 3

    def test_known_return(self):
        """log(110/100) should match computed return."""
        prices = pd.Series([100.0, 110.0], index=pd.date_range("2020-01-01", periods=2))
        ret = compute_log_returns(prices)
        assert abs(ret.iloc[0] - np.log(110 / 100)) < 1e-12

    def test_drops_nonpositive(self):
        """Negative or zero prices are dropped before computing returns."""
        prices = pd.Series([-1.0, 0.0, 100.0, 105.0],
                           index=pd.date_range("2020-01-01", periods=4))
        ret = compute_log_returns(prices)
        assert len(ret) == 1

    def test_sorted_output(self):
        """Returns are computed on sorted dates."""
        dates = pd.date_range("2020-01-01", periods=4)
        prices = pd.Series([105.0, 100.0, 110.0, 108.0], index=dates[::-1])
        ret = compute_log_returns(prices)
        assert ret.index.is_monotonic_increasing

    def test_empty_series(self):
        """Empty price series produces empty log-return series."""
        ret = compute_log_returns(pd.Series([], dtype=float))
        assert len(ret) == 0


# ---------------------------------------------------------------------------
# compute_asset_stats tests
# ---------------------------------------------------------------------------

class TestComputeAssetStats:
    def test_n_is_length(self):
        """n = number of log-return observations."""
        ret = pd.Series(np.random.default_rng(0).normal(0, 0.01, 100))
        stats = compute_asset_stats(ret)
        assert stats["n"] == 100

    def test_mu_hat_matches_numpy(self):
        """μ̂ should equal np.mean of the return array."""
        r = np.random.default_rng(1).normal(0.001, 0.01, 500)
        stats = compute_asset_stats(pd.Series(r))
        assert abs(stats["mu_hat"] - np.mean(r)) < 1e-15

    def test_sigma_hat_uses_ddof1(self):
        """σ̂ should use sample standard deviation (ddof=1)."""
        r = np.random.default_rng(2).normal(0, 0.01, 50)
        stats = compute_asset_stats(pd.Series(r))
        assert abs(stats["sigma_hat"] - np.std(r, ddof=1)) < 1e-15

    def test_derived_is_mu_plus_half_sigma_sq(self):
        """derived = μ̂ + σ̂²/2."""
        r = np.random.default_rng(3).normal(0.001, 0.01, 200)
        stats = compute_asset_stats(pd.Series(r))
        expected = stats["mu_hat"] + stats["sigma_hat"] ** 2 / 2.0
        assert abs(stats["derived"] - expected) < 1e-15

    def test_raises_for_single_observation(self):
        """Fewer than 2 observations should raise ValueError."""
        with pytest.raises(ValueError):
            compute_asset_stats(pd.Series([0.001]))

    def test_lognormal_recovery(self):
        """With n=100,000, estimates should be close to true params."""
        mu_true, sigma_true = 0.001, 0.015
        rng = np.random.default_rng(99)
        r = rng.normal(mu_true, sigma_true, 100_000)
        stats = compute_asset_stats(pd.Series(r))
        assert abs(stats["mu_hat"] - mu_true) < 0.001
        assert abs(stats["sigma_hat"] - sigma_true) < 0.001

    def test_sigma_hat_positive(self):
        """σ̂ must be non-negative."""
        r = pd.Series(np.random.default_rng(4).normal(0, 0.01, 50))
        stats = compute_asset_stats(r)
        assert stats["sigma_hat"] >= 0


# ---------------------------------------------------------------------------
# build_table5 tests
# ---------------------------------------------------------------------------

class TestBuildTable5:
    def test_columns_present(self):
        """Output DataFrame should have the required columns."""
        prices = make_lognormal_series(0.001, 0.01, 200)
        table = build_table5({"TestAsset": prices})
        assert "n" in table.columns
        assert "mu_hat" in table.columns
        assert "sigma_hat" in table.columns
        assert "derived (mu+sigma²/2)" in table.columns

    def test_index_is_asset_names(self):
        """Index of table should be asset names."""
        prices_a = make_lognormal_series(0.001, 0.01, 200)
        prices_b = make_lognormal_series(0.0005, 0.015, 150)
        table = build_table5({"A": prices_a, "B": prices_b})
        assert "A" in table.index
        assert "B" in table.index

    def test_values_are_floats(self):
        """All statistics (except n) should be float."""
        prices = make_lognormal_series(0.001, 0.01, 300)
        table = build_table5({"X": prices})
        assert isinstance(table.loc["X", "mu_hat"], float)
        assert isinstance(table.loc["X", "sigma_hat"], float)


# ---------------------------------------------------------------------------
# stats_from_params tests
# ---------------------------------------------------------------------------

class TestStatsFromParams:
    def test_derived_calculation(self):
        mu, sigma = 0.000644, 0.010355
        s = stats_from_params(mu, sigma)
        expected_derived = mu + sigma ** 2 / 2.0
        assert abs(s["derived"] - expected_derived) < 1e-15

    def test_paper_gold_params(self):
        """Using Gold paper params, derived should match paper value."""
        ref = PAPER_TABLE5["Gold"]
        s = stats_from_params(ref["mu"], ref["sigma"], ref["n"])
        assert abs(s["derived"] - ref["derived"]) < 1e-5


# ---------------------------------------------------------------------------
# PAPER_TABLE5 validation
# ---------------------------------------------------------------------------

class TestPaperTable5:
    def test_all_five_assets_present(self):
        """Paper reference table must contain all five assets."""
        expected = {"Gold", "Silver", "Brent", "Treasury", "NASDAQ"}
        assert set(PAPER_TABLE5.keys()) == expected

    def test_derived_consistent_with_mu_sigma(self):
        """Derived = μ + σ²/2 for each paper entry."""
        for asset, p in PAPER_TABLE5.items():
            computed = p["mu"] + p["sigma"] ** 2 / 2.0
            assert abs(computed - p["derived"]) < 1e-5, \
                f"Derived inconsistent for {asset}"

    def test_all_sigmas_positive(self):
        for asset, p in PAPER_TABLE5.items():
            assert p["sigma"] > 0, f"Sigma not positive for {asset}"

    def test_all_ns_positive(self):
        for asset, p in PAPER_TABLE5.items():
            assert p["n"] > 0, f"n not positive for {asset}"
