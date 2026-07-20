"""
dominance_rules.py
==================
Core implementation of fractional-order stochastic dominance rules:
  - h_ℓ(x) = x^(1/ℓ)
  - 1+ℓ-SD (distributional characterisation via integration against dh_ℓ)
  - 1+ℓ-ASD (asymptotic, lognormal framework)
  - General 1+ℓ-ASD (score-based, tractable ranking)
  - AFSD and ASSD benchmarks
  - Arrow-Pratt relative risk-aversion verification

All computations use float64 and the natural lognormal return framework
W_T = W_0 * ∏_{k=1}^T (1+R_k),  log(1+R_k) ~ N(μ, σ²) i.i.d.

Custom implementation — Context7 found no library equivalent for paper-specific
fractional dominance rules.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate, stats
from typing import Callable, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EPS: float = 1e-12          # equality tolerance
ELL_MIN: float = 1e-6       # smallest ℓ for numerics (avoids 1/ℓ → ∞)


# ---------------------------------------------------------------------------
# 1.  Weighting function h_ℓ
# ---------------------------------------------------------------------------

def h_ell(x: np.ndarray, ell: float) -> np.ndarray:
    """Compute h_ℓ(x) = x^(1/ℓ) element-wise.

    Parameters
    ----------
    x   : positive values at which to evaluate h_ℓ.
    ell : fractional parameter ℓ ∈ (0, 1].

    Returns
    -------
    np.ndarray of same shape as x.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    x = np.asarray(x, dtype=np.float64)
    if np.any(x <= 0):
        raise ValueError("x must be strictly positive for h_ell.")
    return x ** (1.0 / ell)


def dh_ell_dt(t: np.ndarray, ell: float) -> np.ndarray:
    """Density of h_ℓ w.r.t. Lebesgue measure: d/dt h_ℓ(t) = (1/ℓ) t^(1/ℓ - 1).

    Parameters
    ----------
    t   : positive values.
    ell : fractional parameter ℓ ∈ (0, 1].

    Returns
    -------
    np.ndarray of same shape as t.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    t = np.asarray(t, dtype=np.float64)
    return (1.0 / ell) * t ** (1.0 / ell - 1.0)


# ---------------------------------------------------------------------------
# 2.  Arrow-Pratt relative risk aversion
# ---------------------------------------------------------------------------

def arrow_pratt_rra(
    u_prime: Callable[[np.ndarray], np.ndarray],
    u_double_prime: Callable[[np.ndarray], np.ndarray],
    x_grid: np.ndarray,
) -> np.ndarray:
    """Compute R_{U,2}(x) = -x U''(x) / U'(x) on x_grid.

    Parameters
    ----------
    u_prime        : First derivative of utility U'(x).
    u_double_prime : Second derivative of utility U''(x).
    x_grid         : Grid of strictly positive wealth levels.

    Returns
    -------
    Array of RRA values at each grid point.
    """
    x = np.asarray(x_grid, dtype=np.float64)
    up = u_prime(x)
    upp = u_double_prime(x)
    if np.any(up <= 0):
        raise ValueError("U'(x) must be strictly positive (monotone utility).")
    return -x * upp / up


def check_rra_lower_bound(
    u_prime: Callable[[np.ndarray], np.ndarray],
    u_double_prime: Callable[[np.ndarray], np.ndarray],
    ell: float,
    x_grid: np.ndarray,
    tol: float = EPS,
) -> bool:
    """Verify R_{U,2}(x) ≥ -(1/ℓ - 1) everywhere on x_grid.

    The paper shows U ∈ U_{1+ℓ} iff U'(x)/x^{1/ℓ-1} is non-increasing,
    which is equivalent to R_{U,2}(x) ≥ -(1/ℓ - 1).

    Parameters
    ----------
    u_prime        : U'(x).
    u_double_prime : U''(x).
    ell            : Fractional parameter ℓ ∈ (0, 1].
    x_grid         : Positive evaluation grid.
    tol            : Numerical tolerance for ≥.

    Returns
    -------
    True if the RRA lower-bound is satisfied throughout x_grid.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    rra = arrow_pratt_rra(u_prime, u_double_prime, x_grid)
    lower = -(1.0 / ell - 1.0)
    return bool(np.all(rra >= lower - tol))


# ---------------------------------------------------------------------------
# 3.  Utility class membership checks
# ---------------------------------------------------------------------------

def check_utility_class_u1ell(
    u_prime: Callable[[np.ndarray], np.ndarray],
    ell: float,
    x_grid: np.ndarray,
    tol: float = EPS,
) -> bool:
    """Check U ∈ U_{1+ℓ}: U'(x)≥0 and U'(x)/x^{1/ℓ-1} non-increasing.

    Parameters
    ----------
    u_prime : First derivative U'(x).
    ell     : Fractional parameter ℓ ∈ (0, 1].
    x_grid  : Sorted, strictly positive grid.
    tol     : Numerical tolerance.

    Returns
    -------
    True if both conditions hold.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    x = np.asarray(x_grid, dtype=np.float64)
    up = u_prime(x)
    # Condition 1: U'(x) ≥ 0
    if not np.all(up >= -tol):
        return False
    # Condition 2: φ(x) = U'(x) / x^{1/ℓ - 1} non-increasing
    exponent = 1.0 / ell - 1.0
    phi = up / x ** exponent
    diffs = np.diff(phi)
    return bool(np.all(diffs <= tol))


def check_utility_class_u1ell_star(
    u_prime: Callable[[np.ndarray], np.ndarray],
    ell: float,
    x_grid: np.ndarray,
    tol: float = EPS,
) -> bool:
    """Check U ∈ U_{1+ℓ}*: same as U_{1+ℓ} plus boundedness
    0 < inf_x φ(x) ≤ sup_x φ(x) < ∞, where φ(x)=U'(x)/x^{1/ℓ-1}.

    Parameters
    ----------
    u_prime : First derivative U'(x).
    ell     : Fractional parameter ℓ ∈ (0, 1].
    x_grid  : Sorted, strictly positive grid.
    tol     : Numerical tolerance.

    Returns
    -------
    True if U_{1+ℓ}* conditions hold.
    """
    if not check_utility_class_u1ell(u_prime, ell, x_grid, tol):
        return False
    x = np.asarray(x_grid, dtype=np.float64)
    phi = u_prime(x) / x ** (1.0 / ell - 1.0)
    inf_phi = np.min(phi)
    sup_phi = np.max(phi)
    return bool(inf_phi > tol and np.isfinite(sup_phi))


# ---------------------------------------------------------------------------
# 4.  Score function S_i(ℓ)
# ---------------------------------------------------------------------------

def score(mu: float, sigma: float, ell: float) -> float:
    """Compute the 1+ℓ score: S(ℓ) = μ + σ²/(2ℓ).

    Parameters
    ----------
    mu    : Mean log-return μ.
    sigma : Volatility σ > 0.
    ell   : Fractional parameter ℓ ∈ (0, 1].

    Returns
    -------
    Float score value.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    return mu + sigma ** 2 / (2.0 * ell)


def score_array(mu: float, sigma: float, ell_grid: np.ndarray) -> np.ndarray:
    """Vectorised score S(ℓ) = μ + σ²/(2ℓ) over a grid of ℓ values."""
    ell_grid = np.asarray(ell_grid, dtype=np.float64)
    return mu + sigma ** 2 / (2.0 * ell_grid)


# ---------------------------------------------------------------------------
# 5.  Dominance rules (lognormal finite-horizon / asymptotic)
# ---------------------------------------------------------------------------

def asd_1_plus_ell(
    mu_f: float,
    sigma_f: float,
    mu_g: float,
    sigma_g: float,
    ell: float,
    tol: float = EPS,
) -> bool:
    """Check whether F dominates G under 1+ℓ-ASD (lognormal framework).

    Condition (equivalent to finite-horizon and asymptotic lognormal):
      (i)  μ_F + σ_F²/(2ℓ) ≥ μ_G + σ_G²/(2ℓ)
      (ii) σ_F ≤ σ_G
      At least one inequality strict.

    Parameters
    ----------
    mu_f, sigma_f : Parameters for prospect F.
    mu_g, sigma_g : Parameters for prospect G.
    ell           : Fractional parameter ℓ ∈ (0, 1].
    tol           : Numerical tolerance for strict-vs-weak inequalities.

    Returns
    -------
    True if F 1+ℓ-ASD-dominates G.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    s_f = score(mu_f, sigma_f, ell)
    s_g = score(mu_g, sigma_g, ell)
    score_ok = s_f >= s_g - tol
    vol_ok = sigma_f <= sigma_g + tol
    if not (score_ok and vol_ok):
        return False
    # At least one strict inequality
    strict_score = s_f > s_g + tol
    strict_vol = sigma_f < sigma_g - tol
    return strict_score or strict_vol


def general_asd_1_plus_ell(
    mu_f: float,
    sigma_f: float,
    mu_g: float,
    sigma_g: float,
    ell: float,
    tol: float = EPS,
) -> bool:
    """Check whether F dominates G under General 1+ℓ-ASD.

    Condition: S_F(ℓ) > S_G(ℓ), or S_F(ℓ)=S_G(ℓ) and σ_F < σ_G.
    No preliminary volatility restriction on σ_F vs σ_G.

    Parameters
    ----------
    mu_f, sigma_f : Parameters for prospect F.
    mu_g, sigma_g : Parameters for prospect G.
    ell           : Fractional parameter ℓ ∈ (0, 1].
    tol           : Numerical tolerance.

    Returns
    -------
    True if F general-1+ℓ-ASD-dominates G.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    s_f = score(mu_f, sigma_f, ell)
    s_g = score(mu_g, sigma_g, ell)
    if s_f > s_g + tol:
        return True
    if abs(s_f - s_g) <= tol and sigma_f < sigma_g - tol:
        return True
    return False


def afsd_rule(
    mu_f: float,
    sigma_f: float,
    mu_g: float,
    sigma_g: float,
    tol: float = EPS,
) -> bool:
    """Check whether F dominates G under AFSD (lognormal benchmark).

    Condition: μ_F > μ_G and σ_F = σ_G (up to tolerance).

    Parameters
    ----------
    mu_f, sigma_f : Parameters for F.
    mu_g, sigma_g : Parameters for G.
    tol           : Numerical tolerance.

    Returns
    -------
    True if F AFSD-dominates G.
    """
    return (mu_f > mu_g + tol) and (abs(sigma_f - sigma_g) <= tol)


def assd_rule(
    mu_f: float,
    sigma_f: float,
    mu_g: float,
    sigma_g: float,
    tol: float = EPS,
) -> bool:
    """Check whether F dominates G under ASSD (lognormal benchmark).

    Condition: μ_F + σ_F²/2 ≥ μ_G + σ_G²/2 and σ_F ≤ σ_G (at least one strict).

    Parameters
    ----------
    mu_f, sigma_f : Parameters for F.
    mu_g, sigma_g : Parameters for G.
    tol           : Numerical tolerance.

    Returns
    -------
    True if F ASSD-dominates G.
    """
    # ASSD score = S(ℓ=1) = μ + σ²/2
    s_f = mu_f + sigma_f ** 2 / 2.0
    s_g = mu_g + sigma_g ** 2 / 2.0
    score_ok = s_f >= s_g - tol
    vol_ok = sigma_f <= sigma_g + tol
    if not (score_ok and vol_ok):
        return False
    strict_score = s_f > s_g + tol
    strict_vol = sigma_f < sigma_g - tol
    return strict_score or strict_vol


def asd_1_plus_c(
    mu_f: float,
    sigma_f: float,
    mu_g: float,
    sigma_g: float,
    tol: float = EPS,
) -> bool:
    """Check 1+c-ASD dominance (benchmark from the paper).

    Condition: μ_F + σ_F²/2 > μ_G + σ_G²/2 and σ_F ≤ σ_G.

    Parameters
    ----------
    mu_f, sigma_f : Parameters for F.
    mu_g, sigma_g : Parameters for G.
    tol           : Numerical tolerance.

    Returns
    -------
    True if F 1+c-ASD-dominates G.
    """
    s_f = mu_f + sigma_f ** 2 / 2.0
    s_g = mu_g + sigma_g ** 2 / 2.0
    return (s_f > s_g + tol) and (sigma_f <= sigma_g + tol)


# ---------------------------------------------------------------------------
# 6.  Distributional characterisation of 1+ℓ-SD via numerical integration
# ---------------------------------------------------------------------------

def integrated_order_check(
    cdf_f: Callable[[float], float],
    cdf_g: Callable[[float], float],
    ell: float,
    x_grid: np.ndarray,
    tol: float = EPS,
) -> Tuple[np.ndarray, bool]:
    """Check 1+ℓ-SD numerically: I_ℓ(x) = ∫_0^x (G(t)-F(t)) dh_ℓ(t) ≥ 0 ∀x>0.

    Uses dh_ℓ(t) = (1/ℓ) t^{1/ℓ - 1} dt and scipy.integrate.quad for each x.

    Parameters
    ----------
    cdf_f   : CDF of prospect F, callable F(t) returning float in [0,1].
    cdf_g   : CDF of prospect G, callable G(t) returning float in [0,1].
    ell     : Fractional parameter ℓ ∈ (0, 1].
    x_grid  : Sorted array of positive upper limits x at which to evaluate I_ℓ.
    tol     : Tolerance for non-negativity check.

    Returns
    -------
    (I_values, dominates): array of I_ℓ(x) values and boolean True if all ≥ 0.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    x_grid = np.asarray(x_grid, dtype=np.float64)
    if np.any(x_grid <= 0):
        raise ValueError("x_grid must be strictly positive.")

    exponent = 1.0 / ell - 1.0

    def integrand(t: float) -> float:
        return (cdf_g(t) - cdf_f(t)) * (1.0 / ell) * t ** exponent

    I_values = np.zeros(len(x_grid))
    for i, x in enumerate(x_grid):
        val, _ = integrate.quad(integrand, 1e-10, x, limit=200, epsabs=1e-10, epsrel=1e-8)
        I_values[i] = val

    dominates = bool(np.all(I_values >= -tol))
    return I_values, dominates


# ---------------------------------------------------------------------------
# 7.  Lognormal CDFs for distributional checks
# ---------------------------------------------------------------------------

def lognormal_wealth_cdf(
    T: int, mu: float, sigma: float
) -> Callable[[float], float]:
    """Return the CDF of W_T under lognormal framework.

    log(W_T) ~ N(T*μ, T*σ²) for W_T = ∏_{k=1}^T (1+R_k), W_0=1.

    Parameters
    ----------
    T     : Horizon (number of periods).
    mu    : Single-period log-mean.
    sigma : Single-period log-std.

    Returns
    -------
    Callable CDF: F_T(w) = P(W_T ≤ w).
    """
    loc_T = T * mu
    scale_T = sigma * np.sqrt(T)
    dist = stats.lognorm(s=scale_T, scale=np.exp(loc_T))
    return dist.cdf


# ---------------------------------------------------------------------------
# 8.  Threshold computation for pairwise 1+ℓ-ASD
# ---------------------------------------------------------------------------

def compute_min_threshold(
    mu_i: float, sigma_i: float, mu_j: float, sigma_j: float, tol: float = EPS
) -> Optional[float]:
    """Compute ℓ̂_ij^min = min{1, (σ̂_j² - σ̂_i²) / [2(μ̂_i - μ̂_j)]}.

    Valid only when σ_i < σ_j and μ_i > μ_j; returns None otherwise.

    Parameters
    ----------
    mu_i, sigma_i : Parameters of asset i.
    mu_j, sigma_j : Parameters of asset j.
    tol           : Numerical tolerance.

    Returns
    -------
    Threshold ℓ̂ in (0, 1], or None if pair is inadmissible.
    """
    delta_mu = mu_i - mu_j
    delta_sigma2 = sigma_j ** 2 - sigma_i ** 2

    # Need σ_i < σ_j (strictly)
    if sigma_i >= sigma_j - tol:
        return None
    # Need μ_i > μ_j (strictly)
    if delta_mu <= tol:
        return None

    threshold = delta_sigma2 / (2.0 * delta_mu)
    if threshold <= 0:
        return None
    # Paper formula: ℓ̂_ij^min = min{1, (σ_j² - σ_i²) / [2(μ_i - μ_j)]}
    return min(1.0, threshold)


# ---------------------------------------------------------------------------
# 9.  Assumption I check (positivity of asymptotic drift)
# ---------------------------------------------------------------------------

def check_assumption_i(mu: float, sigma: float, ell: float, tol: float = EPS) -> bool:
    """Check Assumption I: μ + σ²/(2ℓ) > 0.

    Parameters
    ----------
    mu, sigma : Lognormal parameters.
    ell       : Fractional parameter.
    tol       : Tolerance.

    Returns
    -------
    True if assumption holds.
    """
    return score(mu, sigma, ell) > tol


# ---------------------------------------------------------------------------
# 10. Pairwise dominance matrix helper
# ---------------------------------------------------------------------------

def pairwise_dominance_matrix(
    names: list[str],
    mus: np.ndarray,
    sigmas: np.ndarray,
    ell: float,
    rule: str = "general",
    tol: float = EPS,
) -> np.ndarray:
    """Compute N×N pairwise dominance matrix for a given rule and ℓ.

    Parameters
    ----------
    names  : Asset names (length N).
    mus    : Mean log-returns (N,).
    sigmas : Volatilities (N,).
    ell    : Fractional parameter ℓ ∈ (0, 1].
    rule   : One of 'general', 'asd', 'afsd', 'assd', '1+c'.
    tol    : Numerical tolerance.

    Returns
    -------
    Boolean N×N matrix D where D[i,j]=True means asset i dominates asset j.
    """
    n = len(names)
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    D = np.zeros((n, n), dtype=bool)

    rule_funcs = {
        "general": lambda mf, sf, mg, sg: general_asd_1_plus_ell(mf, sf, mg, sg, ell, tol),
        "asd":     lambda mf, sf, mg, sg: asd_1_plus_ell(mf, sf, mg, sg, ell, tol),
        "afsd":    lambda mf, sf, mg, sg: afsd_rule(mf, sf, mg, sg, tol),
        "assd":    lambda mf, sf, mg, sg: assd_rule(mf, sf, mg, sg, tol),
        "1+c":     lambda mf, sf, mg, sg: asd_1_plus_c(mf, sf, mg, sg, tol),
    }
    if rule not in rule_funcs:
        raise ValueError(f"Unknown rule '{rule}'. Choose from {list(rule_funcs)}")

    fn = rule_funcs[rule]
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = fn(mus[i], sigmas[i], mus[j], sigmas[j])
    return D
