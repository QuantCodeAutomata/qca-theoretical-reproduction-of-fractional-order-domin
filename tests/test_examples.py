"""
test_examples.py
================
pytest tests for src/examples.py.

Tests reproduce the paper's Example 3.1 (continuity in ℓ) and
Example 4.1 (extra ranking power of general 1+ℓ-ASD), plus
limiting-case analysis.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.examples import (
    example_3_1_setup,
    example_3_1_analysis,
    example_4_1_setup,
    example_4_1_analysis,
    limiting_case_analysis,
)
from src.dominance_rules import score, asd_1_plus_ell, general_asd_1_plus_ell, EPS


# ---------------------------------------------------------------------------
# Example 3.1 tests
# ---------------------------------------------------------------------------

class TestExample31:
    def test_setup_returns_valid_params(self):
        """example_3_1_setup should return valid prospect parameters."""
        params = example_3_1_setup()
        assert "mu_F" in params and "sigma_F" in params
        assert "mu_G" in params and "sigma_G" in params
        assert params["sigma_F"] > 0 and params["sigma_G"] > 0

    def test_continuity_output_structure(self):
        """Analysis should return ell_grid and dominance results."""
        params = example_3_1_setup()
        result = example_3_1_analysis(params, n_ell=100)
        assert "ell_grid" in result
        assert "dominates_asd" in result
        assert "score_diff" in result
        assert len(result["ell_grid"]) == 100

    def test_ell_grid_is_positive(self):
        """ℓ grid must have all positive values."""
        params = example_3_1_setup()
        result = example_3_1_analysis(params, n_ell=200)
        assert np.all(result["ell_grid"] > 0)

    def test_ell_grid_in_unit_interval(self):
        """ℓ grid must be in (0, 1]."""
        params = example_3_1_setup()
        result = example_3_1_analysis(params, n_ell=200)
        assert np.all(result["ell_grid"] <= 1.0)

    def test_score_diff_continuous(self):
        """Score difference S_F - S_G is smooth away from ℓ=0.

        The score μ + σ²/(2ℓ) diverges naturally as ℓ→0, so large consecutive
        differences are expected near the origin. We check continuity only for
        ℓ > 0.1 where the function is well-behaved (derivative ≈ σ²_diff/ℓ²
        is small and the grid step ~1e-4 produces negligible changes).
        """
        params = example_3_1_setup()
        result = example_3_1_analysis(params, n_ell=10_000)
        diff = result["score_diff"]
        ell_grid = result["ell_grid"]
        # Focus on ℓ ∈ (0.1, 1] where score is smooth
        mask = ell_grid > 0.1
        diff_tail = diff[mask]
        jumps = np.abs(np.diff(diff_tail))
        assert np.all(jumps < 1.0), "Score difference has artificial discontinuity for ℓ > 0.1"

    def test_dominance_is_monotone_above_threshold(self):
        """If F dominates G for ℓ ≥ ℓ_min, it should dominate for all larger ℓ."""
        params = example_3_1_setup()
        result = example_3_1_analysis(params, n_ell=1_000)
        dom_arr = result["dominates_asd"]
        # Find first ell where dominance holds
        dom_indices = np.where(dom_arr)[0]
        if len(dom_indices) > 0:
            first_dom = dom_indices[0]
            # Check dominance for all ell after first
            assert np.all(dom_arr[first_dom:]), \
                "Dominance not monotone above threshold"

    def test_score_diff_positive_at_ell_equals_1_if_assd_holds(self):
        """If ASSD holds (sigma_F < sigma_G, S_F > S_G at ell=1), score_diff[-1] > 0."""
        params = example_3_1_setup()
        mu_F, sigma_F = params["mu_F"], params["sigma_F"]
        mu_G, sigma_G = params["mu_G"], params["sigma_G"]
        if sigma_F < sigma_G:
            s_diff_at_1 = score(mu_F, sigma_F, 1.0) - score(mu_G, sigma_G, 1.0)
            if s_diff_at_1 > 0:
                result = example_3_1_analysis(params, n_ell=100)
                assert result["dominates_asd"][-1]

    def test_1c_asd_comparison_included(self):
        """Analysis result should include 1+c-ASD comparison."""
        params = example_3_1_setup()
        result = example_3_1_analysis(params)
        assert "asd_1c_dominates" in result

    def test_analytic_threshold_is_0_225(self):
        """For the given example params, the analytic threshold is 0.225."""
        params = example_3_1_setup()
        result = example_3_1_analysis(params)
        assert result["ell_min_analytic"] is not None
        assert abs(result["ell_min_analytic"] - 0.225) < 1e-10


# ---------------------------------------------------------------------------
# Example 4.1 tests
# ---------------------------------------------------------------------------

class TestExample41:
    def test_setup_returns_valid_params(self):
        """example_4_1_setup should return valid b, rho parameters."""
        params = example_4_1_setup()
        assert "b" in params and "rho" in params
        assert 0 < params["b"] < 1
        assert 0 < params["rho"] < 1

    def test_params_contain_two_prospects(self):
        """Example 4.1 should define two prospect pairs."""
        params = example_4_1_setup()
        assert "mu_F" in params and "sigma_F" in params
        assert "mu_G" in params and "sigma_G" in params

    def test_sigma_F_greater_than_sigma_G(self):
        """By construction, σ_F > σ_G in example 4.1."""
        params = example_4_1_setup()
        assert params["sigma_F"] > params["sigma_G"], \
            "Example 4.1 should have σ_F > σ_G to show 1+ℓ-ASD limitation"

    def test_general_asd_ranks_when_asd_cannot(self):
        """Paper claims general 1+ℓ-ASD ranks the pair when 1+ℓ-ASD fails."""
        params = example_4_1_setup()
        result = example_4_1_analysis(params, n_ell=1000)
        assert "dominates_general" in result
        assert "dominates_asd" in result

        gen_arr = result["dominates_general"]
        asd_arr = result["dominates_asd"]

        # Since σ_F > σ_G, 1+ℓ-ASD should rank zero pairs
        assert not np.any(asd_arr), "1+ℓ-ASD should rank 0 pairs when σ_F > σ_G"
        # General 1+ℓ-ASD should rank all (score excess by construction)
        assert np.any(gen_arr), "General 1+ℓ-ASD should rank some pairs"

    def test_admissible_b_rho_values(self):
        """b and rho must lie strictly in (0,1)."""
        params = example_4_1_setup()
        assert 0 < params["b"] < 1
        assert 0 < params["rho"] < 1

    def test_ell_grid_length(self):
        """The ℓ grid used in example 4.1 analysis should be ≥ 100 points."""
        params = example_4_1_setup()
        result = example_4_1_analysis(params)
        assert len(result["ell_grid"]) >= 100

    def test_output_contains_ell_grid(self):
        """Output must include ell_grid array."""
        params = example_4_1_setup()
        result = example_4_1_analysis(params)
        assert "ell_grid" in result
        assert np.all(result["ell_grid"] > 0)
        assert np.all(result["ell_grid"] <= 1.0)

    def test_sigma_ordering_violated_flag(self):
        """Result should flag that volatility ordering is violated."""
        params = example_4_1_setup()
        result = example_4_1_analysis(params)
        assert result["sigma_ordering_violated"] is True

    def test_invalid_b(self):
        with pytest.raises(ValueError):
            example_4_1_setup(b=0.0)

    def test_invalid_rho(self):
        with pytest.raises(ValueError):
            example_4_1_setup(rho=1.0)


# ---------------------------------------------------------------------------
# Limiting-case analysis tests
# ---------------------------------------------------------------------------

class TestLimitingCaseAnalysis:
    def test_output_structure(self):
        """Limiting case analysis should return structured results."""
        result = limiting_case_analysis(mu=0.001, sigma=0.02)
        assert "ell_grid" in result
        assert "scores" in result
        assert "score_at_1" in result
        assert "score_near_0" in result

    def test_score_at_ell_1_equals_assd(self):
        """S(1) = μ + σ²/2."""
        mu, sigma = 0.001, 0.02
        result = limiting_case_analysis(mu=mu, sigma=sigma)
        expected = mu + sigma ** 2 / 2.0
        assert abs(result["score_at_1"] - expected) < EPS

    def test_score_diverges_at_small_ell(self):
        """Score should be very large for very small ℓ when σ > 0."""
        result = limiting_case_analysis(mu=0.001, sigma=0.02)
        # score near ell=0 >> score at ell=1
        assert result["score_near_0"] > result["score_at_1"] * 10

    def test_score_monotone_decreasing_in_ell(self):
        """Score S(ℓ) is decreasing in ℓ for σ > 0."""
        result = limiting_case_analysis(mu=0.001, sigma=0.02)
        diffs = np.diff(result["scores"])
        assert np.all(diffs <= 0), "Score should decrease as ℓ increases"

    def test_treasury_dominant_at_small_ell(self):
        """With paper params, Treasury's score should be highest at ℓ near 0."""
        from src.summary_stats import PAPER_TABLE5
        ell_small = 0.01
        scores = {
            name: score(PAPER_TABLE5[name]["mu"], PAPER_TABLE5[name]["sigma"], ell_small)
            for name in ["Gold", "Silver", "Brent", "Treasury", "NASDAQ"]
        }
        winner = max(scores, key=lambda k: scores[k])
        assert winner == "Treasury", f"Expected Treasury at small ell, got {winner}"

    def test_silver_dominant_at_ell_1(self):
        """With paper params, Silver's score should be highest at ℓ=1."""
        from src.summary_stats import PAPER_TABLE5
        scores_at_1 = {
            name: score(PAPER_TABLE5[name]["mu"], PAPER_TABLE5[name]["sigma"], 1.0)
            for name in ["Gold", "Silver", "Brent", "Treasury", "NASDAQ"]
        }
        winner = max(scores_at_1, key=lambda k: scores_at_1[k])
        assert winner == "Silver", f"Expected Silver at ell=1, got {winner}"


# ---------------------------------------------------------------------------
# Edge-case tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_example31_with_equal_prospects(self):
        """When F = G, dominance should be False for all ℓ."""
        mu, sigma = 0.001, 0.01
        # Equal prospects: pass as dict
        params = {"mu_F": mu, "sigma_F": sigma, "mu_G": mu, "sigma_G": sigma}
        result = example_3_1_analysis(params, n_ell=100)
        assert not np.any(result["dominates_asd"])

    def test_example31_large_ell_grid(self):
        """10,000-point grid should work without error."""
        params = example_3_1_setup()
        result = example_3_1_analysis(params, n_ell=10_000)
        assert len(result["ell_grid"]) == 10_000

    def test_score_diff_formula_correctness(self):
        """score_diff = S_F(ℓ) - S_G(ℓ) = (μ_F - μ_G) + (σ_F² - σ_G²)/(2ℓ)."""
        params = example_3_1_setup()
        mu_F, sigma_F = params["mu_F"], params["sigma_F"]
        mu_G, sigma_G = params["mu_G"], params["sigma_G"]
        result = example_3_1_analysis(params, n_ell=100)
        ell_grid = result["ell_grid"]
        expected_diff = (mu_F - mu_G) + (sigma_F ** 2 - sigma_G ** 2) / (2 * ell_grid)
        np.testing.assert_allclose(
            result["score_diff"], expected_diff, rtol=1e-10,
            err_msg="Score difference formula incorrect"
        )
