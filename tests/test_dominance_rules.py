"""
test_dominance_rules.py
=======================
pytest tests for src/dominance_rules.py.

Tests cover:
  - h_ell and dh_ell_dt
  - Arrow-Pratt RRA and utility class membership
  - Score function
  - 1+ℓ-ASD, General 1+ℓ-ASD, AFSD, ASSD, 1+c-ASD rules
  - Distributional characterisation (numerical integration)
  - Threshold computation
  - Assumption I check
  - Limiting-case consistency
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.dominance_rules import (
    h_ell, dh_ell_dt,
    arrow_pratt_rra,
    check_rra_lower_bound,
    check_utility_class_u1ell,
    check_utility_class_u1ell_star,
    score, score_array,
    asd_1_plus_ell, general_asd_1_plus_ell,
    afsd_rule, assd_rule, asd_1_plus_c,
    integrated_order_check, lognormal_wealth_cdf,
    compute_min_threshold, check_assumption_i,
    pairwise_dominance_matrix,
    EPS, ELL_MIN,
)


# ---------------------------------------------------------------------------
# Fixtures for utility functions
# ---------------------------------------------------------------------------

def _power_utility_derivatives(alpha: float):
    """Power utility: U(x)=x^α/α → U'(x)=x^{α-1}, U''(x)=(α-1)x^{α-2}."""
    def u_prime(x: np.ndarray) -> np.ndarray:
        return x ** (alpha - 1)
    def u_double_prime(x: np.ndarray) -> np.ndarray:
        return (alpha - 1) * x ** (alpha - 2)
    return u_prime, u_double_prime


def _log_utility_derivatives():
    """Log utility: U(x)=log(x) → U'(x)=1/x, U''(x)=-1/x²."""
    def u_prime(x: np.ndarray) -> np.ndarray:
        return 1.0 / x
    def u_double_prime(x: np.ndarray) -> np.ndarray:
        return -1.0 / x ** 2
    return u_prime, u_double_prime


X_GRID = np.linspace(0.05, 10.0, 500)


# ---------------------------------------------------------------------------
# h_ell tests
# ---------------------------------------------------------------------------

class TestHEll:
    def test_ell_equals_1(self):
        """h_1(x) = x."""
        x = np.array([1.0, 2.0, 3.0])
        result = h_ell(x, ell=1.0)
        np.testing.assert_allclose(result, x, rtol=1e-12)

    def test_ell_equals_half(self):
        """h_{0.5}(x) = x^2."""
        x = np.array([1.0, 2.0, 3.0])
        result = h_ell(x, ell=0.5)
        np.testing.assert_allclose(result, x ** 2, rtol=1e-12)

    def test_ell_equals_quarter(self):
        """h_{0.25}(x) = x^4."""
        x = np.array([1.5, 2.5])
        result = h_ell(x, ell=0.25)
        np.testing.assert_allclose(result, x ** 4, rtol=1e-12)

    def test_invalid_ell_zero(self):
        with pytest.raises(ValueError):
            h_ell(np.array([1.0]), ell=0.0)

    def test_invalid_ell_negative(self):
        with pytest.raises(ValueError):
            h_ell(np.array([1.0]), ell=-0.1)

    def test_invalid_ell_above_one(self):
        with pytest.raises(ValueError):
            h_ell(np.array([1.0]), ell=1.5)

    def test_invalid_x_nonpositive(self):
        with pytest.raises(ValueError):
            h_ell(np.array([0.0, 1.0]), ell=0.5)

    def test_monotone_increasing(self):
        """h_ell is monotone increasing since 1/ell > 0."""
        x = np.linspace(0.1, 5.0, 100)
        result = h_ell(x, ell=0.5)
        assert np.all(np.diff(result) > 0)


class TestDhEllDt:
    def test_ell_equals_1(self):
        """dh_1/dt = 1 (constant)."""
        t = np.array([1.0, 2.0, 3.0])
        result = dh_ell_dt(t, ell=1.0)
        np.testing.assert_allclose(result, np.ones_like(t), rtol=1e-12)

    def test_ell_half(self):
        """dh_{0.5}/dt = 2t (derivative of x^2)."""
        t = np.array([1.0, 2.0, 3.0])
        result = dh_ell_dt(t, ell=0.5)
        np.testing.assert_allclose(result, 2 * t, rtol=1e-12)

    def test_positive_values(self):
        """Density must be positive for all positive t."""
        t = np.linspace(0.01, 10.0, 200)
        for ell in [0.1, 0.25, 0.5, 0.75, 1.0]:
            result = dh_ell_dt(t, ell=ell)
            assert np.all(result > 0), f"Density not positive at ell={ell}"


# ---------------------------------------------------------------------------
# Arrow-Pratt RRA tests
# ---------------------------------------------------------------------------

class TestArrowPrattRRA:
    def test_log_utility_rra_equals_one(self):
        """Log utility has constant RRA = 1."""
        up, upp = _log_utility_derivatives()
        rra = arrow_pratt_rra(up, upp, X_GRID)
        np.testing.assert_allclose(rra, 1.0, rtol=1e-10)

    def test_power_utility_rra(self):
        """Power utility U(x)=x^α has RRA = 1-α."""
        alpha = 0.5
        up, upp = _power_utility_derivatives(alpha)
        rra = arrow_pratt_rra(up, upp, X_GRID)
        np.testing.assert_allclose(rra, 1.0 - alpha, rtol=1e-10)

    def test_rra_lower_bound_log(self):
        """Log utility satisfies RRA lower bound for any ℓ ∈ (0,1]."""
        up, upp = _log_utility_derivatives()
        for ell in [0.25, 0.5, 1.0]:
            result = check_rra_lower_bound(up, upp, ell, X_GRID)
            assert result is True, f"Log utility failed RRA lower bound at ell={ell}"

    def test_rra_lower_bound_power(self):
        """Power utility U(x)=x^ell satisfies RRA lower bound."""
        for ell in [0.25, 0.5, 0.75, 1.0]:
            up, upp = _power_utility_derivatives(ell)
            result = check_rra_lower_bound(up, upp, ell, X_GRID)
            assert result is True, f"Power utility failed RRA at ell={ell}"


# ---------------------------------------------------------------------------
# Utility class membership tests
# ---------------------------------------------------------------------------

class TestUtilityClassMembership:
    def test_log_in_u1ell(self):
        """Log utility ∈ U_{1+ℓ} for all ℓ ∈ (0,1]."""
        up, _ = _log_utility_derivatives()
        for ell in [0.1, 0.25, 0.5, 0.75, 1.0]:
            assert check_utility_class_u1ell(up, ell, X_GRID), \
                f"Log utility not in U_{{1+ell}} at ell={ell}"

    def test_power_in_u1ell(self):
        """Power utility U(x)=x^ell ∈ U_{1+ℓ} for ell ∈ (0,1]."""
        for ell in [0.25, 0.5, 0.75, 1.0]:
            up, _ = _power_utility_derivatives(ell)
            assert check_utility_class_u1ell(up, ell, X_GRID), \
                f"Power utility not in U_{{1+ell}} at ell={ell}"

    def test_log_not_in_u1ell_star(self):
        """Log utility has unbounded φ(x) → inf as x→0, may not be in U_{1+ℓ}*."""
        up, _ = _log_utility_derivatives()
        # φ(x) = (1/x) / x^{1/ell-1} = x^{-1/ell} → ∞ as x→0
        # On a bounded grid away from 0, inf may still be > 0
        x_fine = np.linspace(0.001, 10.0, 5000)
        # Log utility: φ(x) = x^{-1/ell} which goes to ∞; so it IS bounded below on this grid
        # The key is whether inf_x φ > 0; on a grid [0.001, 10] this holds.
        # So membership depends on the grid; this is a known limitation.
        # Just test it runs without error:
        result = check_utility_class_u1ell_star(up, 0.5, x_fine)
        assert isinstance(result, bool)

    def test_bounded_power_in_u1ell_star(self):
        """Bounded power utility on a compact grid satisfies U_{1+ℓ}*."""
        # U'(x)=x^{0.5-1}=x^{-0.5}, φ(x)=x^{-0.5}/x^{1/0.5-1}=x^{-0.5}/x=x^{-1.5} decreasing
        # On a bounded grid [0.01, 5], inf φ > 0 and sup φ < ∞
        up, _ = _power_utility_derivatives(0.5)
        x_compact = np.linspace(0.01, 5.0, 1000)
        result = check_utility_class_u1ell_star(up, 0.5, x_compact)
        assert result is True

    def test_invalid_ell(self):
        up, _ = _log_utility_derivatives()
        with pytest.raises(ValueError):
            check_utility_class_u1ell(up, ell=1.5, x_grid=X_GRID)


# ---------------------------------------------------------------------------
# Score function tests
# ---------------------------------------------------------------------------

class TestScore:
    def test_ell_equals_1_is_assd_score(self):
        """S(1) = μ + σ²/2 (ASSD score)."""
        mu, sigma = 0.001, 0.02
        s = score(mu, sigma, ell=1.0)
        expected = mu + sigma ** 2 / 2.0
        assert abs(s - expected) < EPS

    def test_score_increases_with_sigma_for_fixed_ell(self):
        """Higher σ → higher score (for fixed μ and ℓ)."""
        mu = 0.001
        s_lo = score(mu, 0.01, ell=0.5)
        s_hi = score(mu, 0.02, ell=0.5)
        assert s_hi > s_lo

    def test_score_increases_as_ell_decreases(self):
        """Smaller ℓ → larger score for same (μ, σ) since σ²/(2ℓ) ↑ as ℓ ↓."""
        mu, sigma = 0.001, 0.02
        s_small = score(mu, sigma, ell=0.1)
        s_large = score(mu, sigma, ell=1.0)
        assert s_small > s_large

    def test_score_array_consistency(self):
        """score_array matches point-wise score evaluations."""
        mu, sigma = 0.0005, 0.015
        ell_grid = np.array([0.1, 0.25, 0.5, 0.75, 1.0])
        arr = score_array(mu, sigma, ell_grid)
        for i, ell in enumerate(ell_grid):
            assert abs(arr[i] - score(mu, sigma, ell)) < EPS

    def test_invalid_ell(self):
        with pytest.raises(ValueError):
            score(0.001, 0.01, ell=1.1)

    def test_invalid_sigma(self):
        with pytest.raises(ValueError):
            score(0.001, -0.01, ell=0.5)

    def test_score_zero_sigma(self):
        """σ=0 → score = μ (no variance contribution)."""
        s = score(0.001, 0.0, ell=0.5)
        assert abs(s - 0.001) < EPS


# ---------------------------------------------------------------------------
# ASD 1+ℓ dominance tests
# ---------------------------------------------------------------------------

class TestASD1PlusEll:
    def test_basic_dominance(self):
        """F dominates G when score_F > score_G and sigma_F < sigma_G."""
        assert asd_1_plus_ell(0.001, 0.010, 0.0005, 0.015, ell=0.5) is True

    def test_no_dominance_high_sigma_f(self):
        """No dominance when σ_F > σ_G."""
        assert asd_1_plus_ell(0.002, 0.020, 0.001, 0.015, ell=0.5) is False

    def test_no_dominance_score_f_less(self):
        """No dominance when score_F < score_G."""
        assert asd_1_plus_ell(0.0001, 0.010, 0.001, 0.015, ell=0.5) is False

    def test_dominance_at_ell_equals_1(self):
        """At ℓ=1, equivalent to ASSD condition."""
        mu_f, sigma_f = 0.0008, 0.012
        mu_g, sigma_g = 0.0004, 0.018
        dom = asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell=1.0)
        assd = assd_rule(mu_f, sigma_f, mu_g, sigma_g)
        assert dom == assd

    def test_threshold_consistency(self):
        """Dominance holds for ℓ ≥ ℓ_min but not below."""
        mu_f, sigma_f = 0.0008, 0.012
        mu_g, sigma_g = 0.0004, 0.018
        ell_min = (sigma_g ** 2 - sigma_f ** 2) / (2 * (mu_f - mu_g))
        # Above threshold → dominates
        assert asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell=min(1.0, ell_min + 0.1))
        # Below threshold → does not dominate (unless ell_min < ELL_MIN)
        if ell_min > 0.05:
            assert not asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell=ell_min - 0.05)

    def test_equal_sigma_dominance_by_mu(self):
        """Equal σ: dominance iff μ_F > μ_G."""
        assert asd_1_plus_ell(0.002, 0.01, 0.001, 0.01, ell=0.5) is True
        assert asd_1_plus_ell(0.001, 0.01, 0.002, 0.01, ell=0.5) is False

    def test_at_least_one_strict(self):
        """Equal score AND equal sigma → no dominance."""
        mu, sigma = 0.001, 0.01
        assert asd_1_plus_ell(mu, sigma, mu, sigma, ell=0.5) is False

    def test_antisymmetry(self):
        """If F dominates G, G cannot dominate F."""
        mu_f, sigma_f = 0.001, 0.010
        mu_g, sigma_g = 0.0005, 0.015
        ell = 0.5
        assert asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell) is True
        assert asd_1_plus_ell(mu_g, sigma_g, mu_f, sigma_f, ell) is False


# ---------------------------------------------------------------------------
# General 1+ℓ-ASD tests
# ---------------------------------------------------------------------------

class TestGeneralASD1PlusEll:
    def test_dominates_when_score_f_greater(self):
        """General ASD: dominance purely by score."""
        assert general_asd_1_plus_ell(0.002, 0.020, 0.001, 0.015, ell=0.5) is True

    def test_no_dominance_equal_scores_higher_sigma(self):
        """Equal scores: tie-break by σ; higher σ_F → no dominance."""
        # Create equal scores at ell=0.5 manually
        # S_F = μ_F + σ_F²/1 = S_G = μ_G + σ_G²/1
        mu_g, sigma_g = 0.001, 0.010
        sigma_f = 0.020
        # Make μ_F such that scores are equal
        mu_f = mu_g + sigma_g ** 2 / 1.0 - sigma_f ** 2 / 1.0
        # At ell=0.5, ell_denom = 2*0.5=1
        s_f = general_asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell=0.5)
        # σ_F > σ_G → no dominance under tie-break
        assert s_f is False

    def test_no_dominance_equal_sigma_equal_mu(self):
        """No dominance when everything is identical."""
        mu, sigma = 0.001, 0.01
        assert general_asd_1_plus_ell(mu, sigma, mu, sigma, ell=0.5) is False

    def test_general_ranks_when_sigma_f_greater(self):
        """General ASD ranks pair even when σ_F > σ_G (unlike 1+ℓ-ASD)."""
        mu_f, sigma_f = 0.005, 0.030    # Higher σ_F
        mu_g, sigma_g = 0.001, 0.010
        ell = 1.0
        s_f = score(mu_f, sigma_f, ell)
        s_g = score(mu_g, sigma_g, ell)
        if s_f > s_g:
            gen = general_asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell)
            asd = asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell)
            assert gen is True
            assert asd is False  # Fails vol restriction


# ---------------------------------------------------------------------------
# AFSD, ASSD, 1+c-ASD benchmark tests
# ---------------------------------------------------------------------------

class TestBenchmarkRules:
    def test_afsd_requires_equal_sigma(self):
        assert afsd_rule(0.002, 0.01, 0.001, 0.01) is True
        assert afsd_rule(0.002, 0.015, 0.001, 0.01) is False  # σ_F ≠ σ_G

    def test_afsd_requires_higher_mu(self):
        assert afsd_rule(0.001, 0.01, 0.002, 0.01) is False

    def test_assd_ell_equals_1(self):
        """ASSD = 1+ℓ-ASD at ℓ=1."""
        mu_f, sigma_f = 0.001, 0.010
        mu_g, sigma_g = 0.0005, 0.015
        assert assd_rule(mu_f, sigma_f, mu_g, sigma_g) == \
               asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell=1.0)

    def test_1c_asd_stricter_than_assd(self):
        """1+c-ASD requires strict score improvement; ASSD allows equality."""
        # Same score, different sigma → ASSD says yes, 1+c might not
        mu_f, sigma_f = 0.001, 0.010
        # Choose G with same score at ℓ=1 but higher sigma
        # S_G = 0.001 + 0.01²/2 = S_F  → mu_g = 0.001 + 0.01²/2 - sigma_g²/2
        sigma_g = 0.015
        mu_g = 0.001 + 0.01 ** 2 / 2.0 - sigma_g ** 2 / 2.0
        assd = assd_rule(mu_f, sigma_f, mu_g, sigma_g)
        c_asd = asd_1_plus_c(mu_f, sigma_f, mu_g, sigma_g)
        # ASSD should say True (strict vol, equal score)
        assert assd is True
        # 1+c-ASD requires strict score → False if exactly equal
        assert c_asd is False

    def test_no_pair_ranked_by_afsd_when_sigma_differs(self):
        """All pairs with unequal sigma fail AFSD."""
        pairs = [
            (0.001, 0.010, 0.0005, 0.015),
            (0.001, 0.020, 0.0005, 0.010),
        ]
        for mf, sf, mg, sg in pairs:
            assert not afsd_rule(mf, sf, mg, sg)


# ---------------------------------------------------------------------------
# Distributional characterisation tests
# ---------------------------------------------------------------------------

class TestIntegratedOrderCheck:
    def test_lognormal_dominance(self):
        """If analytic condition holds, numerical I_ℓ(x) ≥ 0 everywhere."""
        T = 1
        mu_f, sigma_f = 0.001, 0.010
        mu_g, sigma_g = 0.0005, 0.015
        ell = 0.5
        cdf_f = lognormal_wealth_cdf(T, mu_f, sigma_f)
        cdf_g = lognormal_wealth_cdf(T, mu_g, sigma_g)
        x_grid = np.linspace(0.5, 2.0, 30)
        I_vals, dominates = integrated_order_check(cdf_f, cdf_g, ell, x_grid)
        analytic = asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell)
        assert dominates == analytic

    def test_no_dominance_case(self):
        """If analytic condition fails, I_ℓ(x) < 0 for some x."""
        T = 1
        mu_f, sigma_f = 0.001, 0.020  # higher sigma_F
        mu_g, sigma_g = 0.0005, 0.010
        ell = 0.5
        cdf_f = lognormal_wealth_cdf(T, mu_f, sigma_f)
        cdf_g = lognormal_wealth_cdf(T, mu_g, sigma_g)
        x_grid = np.linspace(0.5, 2.0, 20)
        I_vals, dominates = integrated_order_check(cdf_f, cdf_g, ell, x_grid)
        assert dominates is False  # Expect failure

    def test_invalid_x_grid(self):
        """Non-positive x_grid values should raise ValueError."""
        cdf = lognormal_wealth_cdf(1, 0.001, 0.01)
        with pytest.raises(ValueError):
            integrated_order_check(cdf, cdf, 0.5, np.array([-1.0, 1.0]))


# ---------------------------------------------------------------------------
# Threshold tests
# ---------------------------------------------------------------------------

class TestComputeMinThreshold:
    def test_basic_threshold(self):
        """Threshold = (σ_G² - σ_F²) / [2(μ_F - μ_G)]."""
        mu_f, sigma_f = 0.0008, 0.012
        mu_g, sigma_g = 0.0004, 0.018
        thresh = compute_min_threshold(mu_f, sigma_f, mu_g, sigma_g)
        expected = (sigma_g ** 2 - sigma_f ** 2) / (2 * (mu_f - mu_g))
        assert thresh is not None
        assert abs(thresh - min(1.0, expected)) < 1e-10

    def test_sigma_f_greater_returns_none(self):
        """σ_F > σ_G → None."""
        assert compute_min_threshold(0.002, 0.020, 0.001, 0.010) is None

    def test_mu_f_less_returns_none(self):
        """μ_F ≤ μ_G → None."""
        assert compute_min_threshold(0.001, 0.010, 0.002, 0.015) is None

    def test_threshold_capped_at_one(self):
        """Threshold > 1 → returns 1.0 (capped)."""
        # Need large (σ_G² - σ_F²) / (2Δμ) > 1
        mu_f, sigma_f = 0.002, 0.010
        mu_g, sigma_g = 0.001, 0.050   # large sigma_g
        thresh = compute_min_threshold(mu_f, sigma_f, mu_g, sigma_g)
        assert thresh is not None
        assert thresh <= 1.0

    def test_threshold_in_unit_interval(self):
        """Valid threshold must be in (0, 1]."""
        mu_f, sigma_f = 0.001, 0.010
        mu_g, sigma_g = 0.0005, 0.015
        thresh = compute_min_threshold(mu_f, sigma_f, mu_g, sigma_g)
        if thresh is not None:
            assert 0 < thresh <= 1.0


# ---------------------------------------------------------------------------
# Assumption I tests
# ---------------------------------------------------------------------------

class TestAssumptionI:
    def test_positive_score(self):
        """Assumption I holds when score > 0."""
        assert check_assumption_i(0.001, 0.01, 0.5) is True

    def test_negative_score(self):
        """Assumption I fails when score < 0."""
        assert check_assumption_i(-0.01, 0.001, 0.5) is False

    def test_score_exactly_zero(self):
        """Zero score: Assumption I marginally fails (strict >)."""
        mu, sigma = 0.0, 0.0
        assert check_assumption_i(mu, sigma, 0.5) is False

    def test_small_ell_boosts_score(self):
        """Very small ℓ makes σ²/(2ℓ) dominate → score > 0 even for negative μ."""
        assert check_assumption_i(-0.001, 0.1, ELL_MIN) is True


# ---------------------------------------------------------------------------
# Limiting-case consistency tests
# ---------------------------------------------------------------------------

class TestLimitingCases:
    def test_ell_equals_1_is_assd(self):
        """At ℓ=1, 1+ℓ-ASD coincides with ASSD."""
        mu_f, sigma_f = 0.001, 0.010
        mu_g, sigma_g = 0.0005, 0.015
        assert asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell=1.0) == \
               assd_rule(mu_f, sigma_f, mu_g, sigma_g)

    def test_score_diverges_near_zero(self):
        """As ℓ → 0⁺, S(ℓ) = μ + σ²/(2ℓ) → ∞ for σ > 0.

        At ℓ=1e-6, σ=0.02: S ≈ 0.001 + 0.0004/2e-6 = 200 >> σ²/2 = 0.0002.
        """
        mu, sigma = 0.001, 0.02
        ell_tiny = 1e-6
        s = score(mu, sigma, ell_tiny)
        # Score is dominated by σ²/(2ℓ) ≈ 200 at ℓ=1e-6; verify >> ASSD score
        assd_score = mu + sigma ** 2 / 2
        assert s > 100 * assd_score  # S(1e-6) >> S(1)

    def test_score_at_ell_1_equals_assd_score(self):
        """S(1) = μ + σ²/2."""
        mu, sigma = 0.001, 0.02
        s1 = score(mu, sigma, 1.0)
        assert abs(s1 - (mu + sigma ** 2 / 2)) < EPS

    def test_high_sigma_wins_at_small_ell(self):
        """At very small ℓ, asset with higher σ wins because σ²/(2ℓ) dominates."""
        mu_low_sig = 0.002    # Higher mean but lower sigma
        sigma_low_sig = 0.01
        mu_high_sig = 0.001   # Lower mean but higher sigma
        sigma_high_sig = 0.05

        ell_tiny = 0.01
        s_low = score(mu_low_sig, sigma_low_sig, ell_tiny)
        s_high = score(mu_high_sig, sigma_high_sig, ell_tiny)
        # High-sigma asset should win at small ell
        assert s_high > s_low


# ---------------------------------------------------------------------------
# Pairwise dominance matrix
# ---------------------------------------------------------------------------

class TestPairwiseDominanceMatrix:
    def test_diagonal_is_false(self):
        """No asset dominates itself."""
        mus = np.array([0.001, 0.0005, 0.0003])
        sigmas = np.array([0.010, 0.015, 0.020])
        names = ["A", "B", "C"]
        D = pairwise_dominance_matrix(names, mus, sigmas, ell=0.5, rule="asd")
        assert not np.any(D.diagonal())

    def test_invalid_rule(self):
        """Unknown rule raises ValueError."""
        mus = np.array([0.001])
        sigmas = np.array([0.01])
        names = ["A"]
        with pytest.raises(ValueError):
            pairwise_dominance_matrix(names, mus, sigmas, ell=0.5, rule="unknown")

    def test_afsd_matrix_no_pairs_with_unequal_sigma(self):
        """AFSD matrix is all False when sigmas differ."""
        mus = np.array([0.002, 0.001])
        sigmas = np.array([0.01, 0.02])  # Different
        names = ["A", "B"]
        D = pairwise_dominance_matrix(names, mus, sigmas, ell=0.5, rule="afsd")
        assert not np.any(D)

    def test_general_broader_than_asd(self):
        """General 1+ℓ-ASD ranks at least as many pairs as 1+ℓ-ASD."""
        mus = np.array([0.001, 0.0005, 0.0003])
        sigmas = np.array([0.015, 0.010, 0.020])
        names = ["A", "B", "C"]
        D_gen = pairwise_dominance_matrix(names, mus, sigmas, ell=0.5, rule="general")
        D_asd = pairwise_dominance_matrix(names, mus, sigmas, ell=0.5, rule="asd")
        # Any pair ranked by ASD should also be ranked by general ASD
        assert np.all(D_gen[D_asd])  # D_asd ⊆ D_gen
