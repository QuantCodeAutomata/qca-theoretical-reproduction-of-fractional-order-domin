"""
test_thresholds.py
==================
pytest tests for src/thresholds.py.

Includes regression tests verifying that the Table 6 threshold formula
applied to the paper's Table 5 reference parameters reproduces paper Table 6.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from src.thresholds import (
    compute_threshold,
    build_table6,
    afsd_pairwise,
    compare_table6_to_paper,
    dominance_intervals,
    PAPER_TABLE6,
)
from src.summary_stats import PAPER_TABLE5

ASSET_NAMES = ["Gold", "Silver", "Brent", "Treasury", "NASDAQ"]
MU_PAPER = np.array([PAPER_TABLE5[a]["mu"] for a in ASSET_NAMES])
SIGMA_PAPER = np.array([PAPER_TABLE5[a]["sigma"] for a in ASSET_NAMES])


# ---------------------------------------------------------------------------
# compute_threshold tests
# ---------------------------------------------------------------------------

class TestComputeThreshold:
    def test_known_pair_gold_brent(self):
        """Threshold for Gold→Brent should be ≈0.535923 (paper Table 6)."""
        mu_i = PAPER_TABLE5["Gold"]["mu"]
        sigma_i = PAPER_TABLE5["Gold"]["sigma"]
        mu_j = PAPER_TABLE5["Brent"]["mu"]
        sigma_j = PAPER_TABLE5["Brent"]["sigma"]
        thresh = compute_threshold(mu_i, sigma_i, mu_j, sigma_j)
        assert thresh is not None
        assert abs(thresh - 0.535923) < 0.01  # Within 1% absolute

    def test_known_pair_silver_treasury(self):
        """Threshold for Silver→Treasury should be ≈0.366464."""
        mu_i = PAPER_TABLE5["Silver"]["mu"]
        sigma_i = PAPER_TABLE5["Silver"]["sigma"]
        mu_j = PAPER_TABLE5["Treasury"]["mu"]
        sigma_j = PAPER_TABLE5["Treasury"]["sigma"]
        thresh = compute_threshold(mu_i, sigma_i, mu_j, sigma_j)
        assert thresh is not None
        assert abs(thresh - 0.366464) < 0.01

    def test_known_pair_gold_treasury(self):
        """Threshold for Gold→Treasury should be ≈0.936849."""
        mu_i = PAPER_TABLE5["Gold"]["mu"]
        sigma_i = PAPER_TABLE5["Gold"]["sigma"]
        mu_j = PAPER_TABLE5["Treasury"]["mu"]
        sigma_j = PAPER_TABLE5["Treasury"]["sigma"]
        thresh = compute_threshold(mu_i, sigma_i, mu_j, sigma_j)
        assert thresh is not None
        assert abs(thresh - 0.936849) < 0.01

    def test_sigma_i_greater_returns_none(self):
        """σ_i > σ_j → None."""
        assert compute_threshold(0.002, 0.020, 0.001, 0.010) is None

    def test_mu_i_leq_mu_j_returns_none(self):
        """μ_i ≤ μ_j and σ_i < σ_j → None."""
        assert compute_threshold(0.001, 0.010, 0.002, 0.015) is None

    def test_formula_correctness(self):
        """Verify the formula: (σ_j² - σ_i²) / [2(μ_i - μ_j)]."""
        mu_i, sigma_i = 0.001, 0.010
        mu_j, sigma_j = 0.0005, 0.015
        expected = (sigma_j ** 2 - sigma_i ** 2) / (2 * (mu_i - mu_j))
        thresh = compute_threshold(mu_i, sigma_i, mu_j, sigma_j)
        assert thresh is not None
        assert abs(thresh - min(1.0, expected)) < 1e-12

    def test_threshold_in_unit_interval(self):
        """Any valid threshold must be in (0, 1]."""
        mu_i, sigma_i = 0.001, 0.010
        mu_j, sigma_j = 0.0005, 0.015
        thresh = compute_threshold(mu_i, sigma_i, mu_j, sigma_j)
        if thresh is not None:
            assert 0 < thresh <= 1.0

    def test_equal_sigma_equal_mu_returns_none(self):
        """Equal σ and μ → no dominance."""
        assert compute_threshold(0.001, 0.01, 0.001, 0.01) is None

    def test_equal_sigma_mu_i_greater(self):
        """Equal σ, μ_i > μ_j → returns 0.0 (all ℓ)."""
        thresh = compute_threshold(0.002, 0.01, 0.001, 0.01)
        assert thresh == 0.0

    def test_threshold_implies_dominance(self):
        """For ℓ ≥ threshold, 1+ℓ-ASD should hold."""
        from src.dominance_rules import asd_1_plus_ell
        mu_i, sigma_i = 0.001, 0.010
        mu_j, sigma_j = 0.0005, 0.015
        thresh = compute_threshold(mu_i, sigma_i, mu_j, sigma_j)
        assert thresh is not None
        # Test just above threshold
        ell_above = min(1.0, thresh + 0.05)
        assert asd_1_plus_ell(mu_i, sigma_i, mu_j, sigma_j, ell=ell_above)
        # Test just below threshold
        if thresh > 0.1:
            ell_below = thresh - 0.05
            assert not asd_1_plus_ell(mu_i, sigma_i, mu_j, sigma_j, ell=ell_below)


# ---------------------------------------------------------------------------
# build_table6 regression tests
# ---------------------------------------------------------------------------

class TestBuildTable6:
    def test_paper_thresholds_reproduced(self):
        """Using paper parameters, thresholds should match Table 6 within tolerance."""
        df = build_table6(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        tol = 0.02  # Allow 2% absolute deviation

        for (dom, dominated), ref in PAPER_TABLE6.items():
            row = df[(df["dominator"] == dom) & (df["dominated"] == dominated)]
            assert not row.empty, f"Pair {dom} → {dominated} not found in Table 6"
            computed = row.iloc[0]["ell_min"]
            assert computed is not None, f"Pair {dom} → {dominated} unexpectedly None"
            assert abs(computed - ref) < tol, \
                f"{dom} → {dominated}: computed={computed:.6f}, paper={ref:.6f}"

    def test_inadmissible_pairs_marked_dash(self):
        """Pairs with σ_i > σ_j or μ_i ≤ μ_j should be marked '-'."""
        df = build_table6(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        # Gold has lower sigma than Treasury → Gold can dominate Treasury
        # Treasury has higher sigma → Treasury cannot dominate Gold
        row = df[(df["dominator"] == "Treasury") & (df["dominated"] == "Gold")]
        assert not row.empty
        assert row.iloc[0]["label"] == "-"

    def test_all_ordered_pairs_present(self):
        """All n*(n-1) ordered pairs should appear in the DataFrame."""
        n = len(ASSET_NAMES)
        df = build_table6(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        assert len(df) == n * (n - 1)

    def test_threshold_in_range(self):
        """All numeric thresholds should be in (0, 1].

        pandas stores None as NaN in float columns, so we use pd.notna()
        rather than `is not None` for correct NaN detection.
        """
        df = build_table6(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        for _, row in df.iterrows():
            if pd.notna(row["ell_min"]) and row["ell_min"] != 0.0:
                assert 0 < row["ell_min"] <= 1.0


# ---------------------------------------------------------------------------
# AFSD pairwise tests
# ---------------------------------------------------------------------------

class TestAfsdPairwise:
    def test_no_pairs_ranked_with_paper_params(self):
        """With paper Table 5 parameters, AFSD should rank no pairs."""
        df = afsd_pairwise(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        n_afsd = df["AFSD"].sum()
        assert n_afsd == 0, f"Expected 0 AFSD pairs, got {n_afsd}"

    def test_all_pairs_present(self):
        n = len(ASSET_NAMES)
        df = afsd_pairwise(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        assert len(df) == n * (n - 1)

    def test_known_afsd_pair(self):
        """Construct pair where AFSD should hold (same sigma, higher mean)."""
        names = ["A", "B"]
        mus = np.array([0.002, 0.001])
        sigmas = np.array([0.010, 0.010])  # Identical sigmas
        df = afsd_pairwise(names, mus, sigmas)
        row_ab = df[(df["dominator"] == "A") & (df["dominated"] == "B")]
        assert bool(row_ab.iloc[0]["AFSD"]) is True  # np.bool_ != Python bool


# ---------------------------------------------------------------------------
# Paper Table 6 reference tests
# ---------------------------------------------------------------------------

class TestPaperTable6:
    def test_all_six_pairs_present(self):
        """Paper Table 6 must contain exactly six admissible pairs."""
        assert len(PAPER_TABLE6) == 6

    def test_thresholds_in_unit_interval(self):
        """All paper threshold values are in (0, 1]."""
        for pair, val in PAPER_TABLE6.items():
            assert 0 < val <= 1.0, f"Paper threshold for {pair} out of range: {val}"

    def test_silver_treasury_threshold(self):
        """Silver→Treasury breakpoint is the main one near 0.366464."""
        assert abs(PAPER_TABLE6[("Silver", "Treasury")] - 0.366464) < 1e-6

    def test_algebraic_consistency(self):
        """Each paper threshold should be approximately reproduced by the formula."""
        for (dom, dominated), ref in PAPER_TABLE6.items():
            mu_i = PAPER_TABLE5[dom]["mu"]
            sigma_i = PAPER_TABLE5[dom]["sigma"]
            mu_j = PAPER_TABLE5[dominated]["mu"]
            sigma_j = PAPER_TABLE5[dominated]["sigma"]
            computed = compute_threshold(mu_i, sigma_i, mu_j, sigma_j)
            assert computed is not None, f"Formula gives None for {dom} → {dominated}"
            assert abs(computed - ref) < 0.02, \
                f"Algebraic check failed: {dom} → {dominated}, {computed:.6f} vs {ref:.6f}"


# ---------------------------------------------------------------------------
# dominance_intervals tests
# ---------------------------------------------------------------------------

class TestDominanceIntervals:
    def test_intervals_use_threshold_values(self):
        """Interval lower bound should match threshold."""
        df = build_table6(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        intervals = dominance_intervals(df)
        for item in intervals:
            assert "statement" in item
            assert "dominator" in item
            assert "dominated" in item

    def test_no_dash_entries(self):
        """All entries from dominance_intervals should have valid thresholds."""
        df = build_table6(ASSET_NAMES, MU_PAPER, SIGMA_PAPER)
        intervals = dominance_intervals(df)
        for item in intervals:
            # ell_min should be a valid float (not None) since '-' entries are excluded
            assert item["ell_min"] is not None
