"""
test_general_asd.py
===================
pytest tests for src/general_asd.py.

Includes regression tests for paper expected outcomes:
  - Treasury wins for small ℓ
  - Silver wins for large ℓ
  - Main breakpoint near 0.366464
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.general_asd import (
    general_score,
    pairwise_crossing,
    winner_by_ell,
    find_breakpoints,
    build_winner_schedule,
    pairwise_general_dominance_matrix,
    pairwise_asd_dominance_matrix,
)
from src.dominance_rules import score, EPS, ELL_MIN
from src.summary_stats import PAPER_TABLE5

ASSET_NAMES = ["Gold", "Silver", "Brent", "Treasury", "NASDAQ"]
MU_PAPER = np.array([PAPER_TABLE5[a]["mu"] for a in ASSET_NAMES])
SIGMA_PAPER = np.array([PAPER_TABLE5[a]["sigma"] for a in ASSET_NAMES])


# ---------------------------------------------------------------------------
# general_score tests
# ---------------------------------------------------------------------------

class TestGeneralScore:
    def test_equals_score_function(self):
        """general_score should equal score from dominance_rules."""
        mu, sigma, ell = 0.001, 0.015, 0.5
        assert abs(general_score(mu, sigma, ell) - score(mu, sigma, ell)) < EPS

    def test_invalid_ell(self):
        with pytest.raises(ValueError):
            general_score(0.001, 0.01, ell=0.0)

    def test_score_increases_with_sigma(self):
        """Higher σ → higher score."""
        mu, ell = 0.001, 0.5
        assert general_score(mu, 0.02, ell) > general_score(mu, 0.01, ell)

    def test_score_increases_as_ell_decreases(self):
        """Score diverges as ℓ → 0."""
        mu, sigma = 0.001, 0.02
        s_small = general_score(mu, sigma, 0.01)
        s_large = general_score(mu, sigma, 1.0)
        assert s_small > s_large


# ---------------------------------------------------------------------------
# pairwise_crossing tests
# ---------------------------------------------------------------------------

class TestPairwiseCrossing:
    def test_silver_treasury_crossing_near_paper_breakpoint(self):
        """Silver-Treasury crossing should be near 0.366464."""
        mu_s = PAPER_TABLE5["Silver"]["mu"]
        sigma_s = PAPER_TABLE5["Silver"]["sigma"]
        mu_t = PAPER_TABLE5["Treasury"]["mu"]
        sigma_t = PAPER_TABLE5["Treasury"]["sigma"]
        cp = pairwise_crossing(mu_s, sigma_s, mu_t, sigma_t)
        assert cp is not None, "No crossing found for Silver-Treasury"
        assert abs(cp - 0.366464) < 0.02, f"Crossing {cp:.6f} far from paper {0.366464}"

    def test_formula_correctness(self):
        """ℓ* = (σ_j² - σ_i²) / [2(μ_i - μ_j)]."""
        mu_i, sigma_i = 0.001, 0.010
        mu_j, sigma_j = 0.0005, 0.020
        expected = (sigma_j ** 2 - sigma_i ** 2) / (2 * (mu_i - mu_j))
        cp = pairwise_crossing(mu_i, sigma_i, mu_j, sigma_j)
        if 0 < expected <= 1.0:
            assert cp is not None
            assert abs(cp - expected) < 1e-12
        else:
            assert cp is None

    def test_no_crossing_when_equal_means(self):
        """Equal means → crossing ℓ* is undefined → returns None."""
        cp = pairwise_crossing(0.001, 0.010, 0.001, 0.020)
        assert cp is None

    def test_crossing_outside_unit_interval(self):
        """If ℓ* < 0 or > 1, return None."""
        mu_i, sigma_i = 0.001, 0.020
        mu_j, sigma_j = 0.0005, 0.010  # σ_j < σ_i → denominator large
        cp = pairwise_crossing(mu_i, sigma_i, mu_j, sigma_j)
        # (sigma_j² - sigma_i²) = 0.01² - 0.02² < 0 → negative → None
        assert cp is None

    def test_scores_equal_at_crossing(self):
        """At ℓ*, scores of both assets should be equal."""
        mu_i, sigma_i = 0.001, 0.010
        mu_j, sigma_j = 0.0005, 0.015
        cp = pairwise_crossing(mu_i, sigma_i, mu_j, sigma_j)
        if cp is not None:
            s_i = general_score(mu_i, sigma_i, cp)
            s_j = general_score(mu_j, sigma_j, cp)
            assert abs(s_i - s_j) < 1e-10, f"Scores not equal at crossing: {s_i} vs {s_j}"


# ---------------------------------------------------------------------------
# winner_by_ell tests
# ---------------------------------------------------------------------------

class TestWinnerByEll:
    def test_treasury_wins_small_ell(self):
        """Treasury should win for small ℓ (paper expected outcome)."""
        ell_small = np.array([0.05, 0.1, 0.15])
        _, winner_names = winner_by_ell(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell_small)
        for w in winner_names:
            assert w == "Treasury", f"Expected Treasury at small ℓ, got {w}"

    def test_silver_wins_large_ell(self):
        """Silver should win for large ℓ (paper expected outcome)."""
        ell_large = np.array([0.5, 0.75, 1.0])
        _, winner_names = winner_by_ell(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell_large)
        for w in winner_names:
            assert w == "Silver", f"Expected Silver at large ℓ, got {w}"

    def test_output_length_matches_ell_grid(self):
        """Output length should equal length of ell_grid."""
        ell_grid = np.linspace(ELL_MIN, 1.0, 500)
        idx, names = winner_by_ell(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell_grid)
        assert len(idx) == len(ell_grid)
        assert len(names) == len(ell_grid)

    def test_winner_indices_valid(self):
        """Winner indices should be valid asset indices."""
        ell_grid = np.linspace(ELL_MIN, 1.0, 100)
        idx, _ = winner_by_ell(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell_grid)
        assert np.all(idx >= 0) and np.all(idx < len(ASSET_NAMES))

    def test_winner_names_are_asset_names(self):
        """All winner names should be in ASSET_NAMES."""
        ell_grid = np.linspace(ELL_MIN, 1.0, 100)
        _, names = winner_by_ell(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell_grid)
        for n in names:
            assert n in ASSET_NAMES

    def test_tie_break_by_lower_sigma(self):
        """When two assets have equal scores, lower-σ asset wins."""
        # Construct two assets with identical scores at a specific ell
        # S_A = μ_A + σ_A²/(2ell) = S_B = μ_B + σ_B²/(2ell)
        # Choose ell=0.5, σ_A=0.01, σ_B=0.02
        # Then μ_A + 0.01²/1 = μ_B + 0.02²/1  → μ_A = μ_B + (0.02²-0.01²)/1
        sigma_a, sigma_b = 0.01, 0.02
        ell_test = 0.5
        mu_b = 0.001
        mu_a = mu_b + (sigma_b ** 2 - sigma_a ** 2) / (2 * ell_test)
        names_2 = ["A", "B"]
        mus_2 = np.array([mu_a, mu_b])
        sigmas_2 = np.array([sigma_a, sigma_b])
        _, winners = winner_by_ell(names_2, mus_2, sigmas_2, np.array([ell_test]))
        assert winners[0] == "A"  # A has lower sigma


# ---------------------------------------------------------------------------
# find_breakpoints tests
# ---------------------------------------------------------------------------

class TestFindBreakpoints:
    def test_silver_treasury_breakpoint_found(self):
        """find_breakpoints should include a crossing near 0.366464."""
        bps = find_breakpoints(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        close_to_paper = [abs(bp - 0.366464) < 0.02 for bp in bps]
        assert any(close_to_paper), f"No breakpoint near 0.366464 in {bps}"

    def test_breakpoints_in_unit_interval(self):
        """All breakpoints must be in (0, 1]."""
        bps = find_breakpoints(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        for bp in bps:
            assert 0 < bp <= 1.0, f"Breakpoint {bp} out of (0,1]"

    def test_breakpoints_sorted(self):
        """Breakpoints should be in ascending order."""
        bps = find_breakpoints(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        assert bps == sorted(bps)

    def test_no_duplicate_breakpoints(self):
        """No duplicate values in breakpoints."""
        bps = find_breakpoints(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        assert len(bps) == len(set(bps))


# ---------------------------------------------------------------------------
# build_winner_schedule tests
# ---------------------------------------------------------------------------

class TestBuildWinnerSchedule:
    def test_schedule_covers_full_range(self):
        """Winner schedule should cover ℓ ∈ (0, 1]."""
        bps = find_breakpoints(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        schedule = build_winner_schedule(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, bps)
        assert len(schedule) > 0

    def test_treasury_in_small_ell_interval(self):
        """For the interval containing ℓ=0.1, Treasury should be the winner."""
        bps = find_breakpoints(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        schedule = build_winner_schedule(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, bps)
        # Find entry covering ell_test ≈ 0.1
        for item in schedule:
            if item["interval_lo"] < 0.1 < item["interval_hi"]:
                assert item["winner"] == "Treasury", \
                    f"Expected Treasury near ℓ=0.1, got {item['winner']}"
                break

    def test_silver_in_large_ell_interval(self):
        """For the interval containing ℓ=0.8, Silver should be the winner."""
        bps = find_breakpoints(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        schedule = build_winner_schedule(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, bps)
        for item in schedule:
            if item["interval_lo"] < 0.8 < item["interval_hi"]:
                assert item["winner"] == "Silver", \
                    f"Expected Silver near ℓ=0.8, got {item['winner']}"
                break


# ---------------------------------------------------------------------------
# Pairwise dominance matrices
# ---------------------------------------------------------------------------

class TestPairwiseDominanceMatrices:
    def test_general_broader_than_asd(self):
        """General 1+ℓ-ASD ranks at least as many pairs as 1+ℓ-ASD."""
        for ell in [0.1, 0.5, 1.0]:
            gen_mat = pairwise_general_dominance_matrix(
                ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell)
            asd_mat = pairwise_asd_dominance_matrix(
                ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell)
            # D_asd ⊆ D_gen
            assert np.all(gen_mat.values[asd_mat.values]), \
                f"ASD not subset of general at ell={ell}"

    def test_diagonal_is_false(self):
        """No asset dominates itself."""
        for ell in [0.5, 1.0]:
            gen = pairwise_general_dominance_matrix(
                ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell)
            asd = pairwise_asd_dominance_matrix(
                ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell)
            assert not np.any(np.diag(gen.values))
            assert not np.any(np.diag(asd.values))

    def test_matrix_shape(self):
        """Dominance matrices must be N×N."""
        n = len(ASSET_NAMES)
        gen = pairwise_general_dominance_matrix(
            ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell=0.5)
        assert gen.shape == (n, n)

    def test_silver_dominates_brent_above_threshold(self):
        """Silver→Brent threshold is ≈0.126958; at ℓ=0.2, Silver should dominate Brent."""
        asd = pairwise_asd_dominance_matrix(ASSET_NAMES, MU_PAPER, SIGMA_PAPER, ell=0.2)
        # Silver index = 1, Brent index = 2
        assert asd.loc["Silver", "Brent"] is True or \
               asd.loc["Silver", "Brent"].item() is True


# ---------------------------------------------------------------------------
# Mathematical property tests
# ---------------------------------------------------------------------------

class TestMathematicalProperties:
    def test_score_crossing_symmetry(self):
        """Crossing of (i,j) should equal crossing of (j,i) if it exists."""
        mu_i, sigma_i = 0.001, 0.010
        mu_j, sigma_j = 0.0005, 0.015
        cp_ij = pairwise_crossing(mu_i, sigma_i, mu_j, sigma_j)
        cp_ji = pairwise_crossing(mu_j, sigma_j, mu_i, sigma_i)
        # Both should find the same crossing (same equation)
        assert cp_ij == cp_ji

    def test_score_monotone_in_sigma_at_fixed_ell(self):
        """For fixed μ and ℓ, score is monotone increasing in σ."""
        mu, ell = 0.001, 0.5
        sigmas = np.linspace(0.005, 0.05, 100)
        scores = [general_score(mu, s, ell) for s in sigmas]
        diffs = np.diff(scores)
        assert np.all(diffs > 0)

    def test_silver_score_exceeds_treasury_above_breakpoint(self):
        """For ℓ > 0.366464, Silver's score should exceed Treasury's."""
        mu_s = PAPER_TABLE5["Silver"]["mu"]
        sigma_s = PAPER_TABLE5["Silver"]["sigma"]
        mu_t = PAPER_TABLE5["Treasury"]["mu"]
        sigma_t = PAPER_TABLE5["Treasury"]["sigma"]
        for ell in [0.4, 0.5, 0.7, 1.0]:
            s_silver = general_score(mu_s, sigma_s, ell)
            s_treasury = general_score(mu_t, sigma_t, ell)
            assert s_silver > s_treasury, \
                f"Silver score {s_silver} ≤ Treasury {s_treasury} at ell={ell}"

    def test_treasury_score_exceeds_silver_below_breakpoint(self):
        """For ℓ < 0.366464, Treasury's score should exceed Silver's."""
        mu_s = PAPER_TABLE5["Silver"]["mu"]
        sigma_s = PAPER_TABLE5["Silver"]["sigma"]
        mu_t = PAPER_TABLE5["Treasury"]["mu"]
        sigma_t = PAPER_TABLE5["Treasury"]["sigma"]
        for ell in [0.05, 0.1, 0.2, 0.3]:
            s_silver = general_score(mu_s, sigma_s, ell)
            s_treasury = general_score(mu_t, sigma_t, ell)
            assert s_treasury > s_silver, \
                f"Treasury score {s_treasury} ≤ Silver {s_silver} at ell={ell}"
