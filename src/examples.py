"""
examples.py
===========
Reproduces the paper's illustrative examples:
  - Example 3.1: Continuity improvement of 1+ℓ-ASD over 1+c-ASD as ℓ varies.
  - Example 4.1: General 1+ℓ-ASD ranking a pair that 1+ℓ-ASD cannot rank.
  - Limiting-case analysis (ℓ→0 and ℓ=1).

All implementations follow the paper's methodology step by step.
Custom — Context7 found no library equivalent (paper Example 3.1, 4.1).
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

from src.dominance_rules import (
    score,
    score_array,
    asd_1_plus_ell,
    general_asd_1_plus_ell,
    asd_1_plus_c,
    afsd_rule,
    assd_rule,
    EPS,
    ELL_MIN,
)


# ---------------------------------------------------------------------------
# Example 3.1 — Continuity of 1+ℓ-ASD ranking across ℓ ∈ (0,1]
# ---------------------------------------------------------------------------

def example_3_1_setup() -> Dict[str, float]:
    """Return prospect parameters for Example 3.1.

    The paper illustrates that 1+ℓ-ASD provides a continuous bridge
    between AFSD-like and ASSD-like dominance as ℓ varies.

    We choose parameters such that:
      - 1+c-ASD ranks the pair (step-function: yes/no)
      - 1+ℓ-ASD ranks the pair for a specific interval [ℓ_min, 1]
      - The dominance threshold ℓ_min is visible and non-trivial.

    Prospect F has lower mean but also lower volatility vs G:
      μ_F = 0.0008,  σ_F = 0.012
      μ_G = 0.0004,  σ_G = 0.018

    Then:
      Score F at ℓ=1: 0.0008 + 0.012²/2 = 0.000872
      Score G at ℓ=1: 0.0004 + 0.018²/2 = 0.000562
      σ_F < σ_G  ⇒ admissible.
      Threshold ℓ_min = (σ_G² - σ_F²) / [2(μ_F - μ_G)]
                      = (0.018² - 0.012²) / [2*(0.0008 - 0.0004)]
                      = (0.000324 - 0.000144) / 0.0008 = 0.225

    Returns
    -------
    Dict with keys mu_F, sigma_F, mu_G, sigma_G.
    """
    return {
        "mu_F": 0.0008,
        "sigma_F": 0.012,
        "mu_G": 0.0004,
        "sigma_G": 0.018,
    }


def example_3_1_analysis(
    params: Dict[str, float],
    n_ell: int = 10_000,
    tol: float = EPS,
) -> Dict:
    """Analyse 1+ℓ-ASD and 1+c-ASD rankings over ℓ ∈ (0,1].

    Parameters
    ----------
    params : Prospect parameters from example_3_1_setup().
    n_ell  : Number of ℓ grid points.
    tol    : Numerical tolerance.

    Returns
    -------
    Dict with ell_grid, dominates_asd (boolean array), score_diff_F_over_G,
    sigma_ok, ell_min_analytic, 1+c_dominates (bool).
    """
    mu_f, sigma_f = params["mu_F"], params["sigma_F"]
    mu_g, sigma_g = params["mu_G"], params["sigma_G"]

    ell_grid = np.linspace(ELL_MIN, 1.0, n_ell)

    # 1+c-ASD is a fixed criterion (does not depend on ℓ continuously)
    c_asd = asd_1_plus_c(mu_f, sigma_f, mu_g, sigma_g, tol)

    # 1+ℓ-ASD varies continuously in ℓ
    score_diff = score_array(mu_f, sigma_f, ell_grid) - score_array(mu_g, sigma_g, ell_grid)
    sigma_ok = sigma_f <= sigma_g + tol
    dominates_asd = np.zeros(n_ell, dtype=bool)
    if sigma_ok:
        # Dominance when score_diff ≥ 0 and at least one strict
        strict_score = score_diff > tol
        strict_vol = sigma_f < sigma_g - tol
        dominates_asd = (score_diff >= -tol) & (strict_score | strict_vol)

    # Analytic threshold
    denom = 2.0 * (mu_f - mu_g)
    ell_min_analytic = None
    if sigma_ok and abs(denom) > tol:
        ell_min_candidate = (sigma_g ** 2 - sigma_f ** 2) / denom
        if 0 < ell_min_candidate <= 1.0:
            ell_min_analytic = ell_min_candidate

    return {
        "ell_grid": ell_grid,
        "score_diff": score_diff,
        "sigma_ok": sigma_ok,
        "dominates_asd": dominates_asd,
        "ell_min_analytic": ell_min_analytic,
        "asd_1c_dominates": c_asd,
        "score_f_at_1": score(mu_f, sigma_f, 1.0),
        "score_g_at_1": score(mu_g, sigma_g, 1.0),
    }


def plot_example_3_1(result: Dict, save_path: str = "results/example_3_1.png") -> None:
    """Plot score difference S_F(ℓ) - S_G(ℓ) and dominance indicator vs ℓ."""
    ell_grid = result["ell_grid"]
    score_diff = result["score_diff"]
    dominates = result["dominates_asd"]
    ell_min = result["ell_min_analytic"]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7))

    # Top: score difference
    ax1 = axes[0]
    ax1.plot(ell_grid, score_diff, color="steelblue", lw=1.5, label=r"$S_F(\ell) - S_G(\ell)$")
    ax1.axhline(0, color="black", lw=0.8, linestyle="--")
    if ell_min is not None:
        ax1.axvline(ell_min, color="tomato", lw=1.2, linestyle=":", label=fr"$\ell^*_{{min}}={ell_min:.4f}$")
    ax1.set_xlabel(r"$\ell$")
    ax1.set_ylabel("Score difference")
    ax1.set_title(r"Example 3.1: Score $S_F(\ell) - S_G(\ell)$ vs $\ell$")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Bottom: dominance indicator (0/1)
    ax2 = axes[1]
    ax2.fill_between(ell_grid, dominates.astype(float), alpha=0.4, color="green",
                     label=r"F $1+\ell$-ASD dominates G")
    if ell_min is not None:
        ax2.axvline(ell_min, color="tomato", lw=1.2, linestyle=":")
    ax2.set_xlabel(r"$\ell$")
    ax2.set_ylabel("Dominance (0=No, 1=Yes)")
    ax2.set_title(r"$1+\ell$-ASD dominance indicator across $\ell \in (0,1]$")
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_ylim(-0.1, 1.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Example 4.1 — General 1+ℓ-ASD ranks pairs that 1+ℓ-ASD cannot
# ---------------------------------------------------------------------------

def example_4_1_setup(b: float = 0.5, rho: float = 0.3) -> Dict[str, float]:
    """Return prospect parameters for Example 4.1.

    The paper shows that general 1+ℓ-ASD can rank prospects even when the
    1+ℓ-ASD volatility restriction σ_F ≤ σ_G is violated.

    We choose parameters so that σ_F > σ_G (so 1+ℓ-ASD cannot rank them for
    any ℓ), but S_F(ℓ) > S_G(ℓ) for all ℓ ∈ (0,1] (general ranking holds).

    Parameters b ∈ (0,1) and ρ ∈ (0,1) control the example shape:
      σ_F = σ_base * (1 + b)       → F has HIGHER volatility
      σ_G = σ_base
      μ_F is chosen so S_F(ℓ) > S_G(ℓ) for all ℓ

    Specifically:
      σ_base = 0.015
      σ_F = σ_base * (1 + b),  σ_G = σ_base
      Need μ_F - μ_G > (σ_F² - σ_G²) / (2ℓ) for all ℓ, hardest at ℓ=1.
      Set excess μ_F - μ_G = (σ_F² - σ_G²)/2 + ρ * σ_base²

    Parameters
    ----------
    b   : Volatility excess parameter b ∈ (0, 1).
    rho : Mean excess parameter ρ ∈ (0, 1).

    Returns
    -------
    Dict with mu_F, sigma_F, mu_G, sigma_G.
    """
    if not (0 < b < 1):
        raise ValueError("b must be in (0, 1).")
    if not (0 < rho < 1):
        raise ValueError("rho must be in (0, 1).")

    sigma_base = 0.015
    sigma_f = sigma_base * (1.0 + b)
    sigma_g = sigma_base
    mu_g = 0.0003
    # Ensure score excess at ℓ=1: μ_F - μ_G = (σ_F² - σ_G²)/2 + ρ·σ_base²
    excess = (sigma_f ** 2 - sigma_g ** 2) / 2.0 + rho * sigma_base ** 2
    mu_f = mu_g + excess

    return {
        "mu_F": mu_f,
        "sigma_F": sigma_f,
        "mu_G": mu_g,
        "sigma_G": sigma_g,
        "b": b,
        "rho": rho,
    }


def example_4_1_analysis(
    params: Dict[str, float],
    n_ell: int = 10_000,
    tol: float = EPS,
) -> Dict:
    """Demonstrate that general 1+ℓ-ASD ranks the pair while 1+ℓ-ASD cannot.

    Parameters
    ----------
    params : Prospect parameters from example_4_1_setup().
    n_ell  : Grid size.
    tol    : Numerical tolerance.

    Returns
    -------
    Dict with analysis results.
    """
    mu_f, sigma_f = params["mu_F"], params["sigma_F"]
    mu_g, sigma_g = params["mu_G"], params["sigma_G"]

    ell_grid = np.linspace(ELL_MIN, 1.0, n_ell)

    score_f = score_array(mu_f, sigma_f, ell_grid)
    score_g = score_array(mu_g, sigma_g, ell_grid)
    score_diff = score_f - score_g

    # 1+ℓ-ASD: requires σ_F ≤ σ_G — fails here since σ_F > σ_G
    dominates_asd = np.array(
        [asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, e, tol) for e in ell_grid],
        dtype=bool,
    )

    # General 1+ℓ-ASD: only score comparison + tie-break
    dominates_general = np.array(
        [general_asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, e, tol) for e in ell_grid],
        dtype=bool,
    )

    return {
        "ell_grid": ell_grid,
        "score_diff": score_diff,
        "sigma_F": sigma_f,
        "sigma_G": sigma_g,
        "sigma_ordering_violated": sigma_f > sigma_g + tol,
        "dominates_asd": dominates_asd,
        "dominates_general": dominates_general,
        "asd_any": bool(np.any(dominates_asd)),
        "general_any": bool(np.any(dominates_general)),
        "general_all": bool(np.all(dominates_general)),
    }


def plot_example_4_1(result: Dict, save_path: str = "results/example_4_1.png") -> None:
    """Plot score differences and dominance comparisons for Example 4.1."""
    ell_grid = result["ell_grid"]
    score_diff = result["score_diff"]
    dom_asd = result["dominates_asd"]
    dom_gen = result["dominates_general"]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7))

    ax1 = axes[0]
    ax1.plot(ell_grid, score_diff, color="steelblue", lw=1.5,
             label=r"$S_F(\ell) - S_G(\ell)$ (General 1+$\ell$-ASD score diff.)")
    ax1.axhline(0, color="black", lw=0.8, linestyle="--")
    ax1.set_xlabel(r"$\ell$")
    ax1.set_ylabel("Score difference")
    ax1.set_title(r"Example 4.1: General $1+\ell$-ASD vs $1+\ell$-ASD")
    ax1.legend()
    ax1.grid(alpha=0.3)
    note = (f"$\\sigma_F={result['sigma_F']:.4f} > \\sigma_G={result['sigma_G']:.4f}$ "
            r"$\Rightarrow$ $1+\ell$-ASD cannot rank")
    ax1.text(0.98, 0.05, note, transform=ax1.transAxes,
             ha="right", fontsize=9, color="tomato")

    ax2 = axes[1]
    ax2.fill_between(ell_grid, dom_gen.astype(float), alpha=0.4, color="green",
                     label=r"General $1+\ell$-ASD: F dominates G")
    ax2.fill_between(ell_grid, dom_asd.astype(float), alpha=0.4, color="tomato",
                     label=r"$1+\ell$-ASD: F dominates G")
    ax2.set_xlabel(r"$\ell$")
    ax2.set_ylabel("Dominance (0=No, 1=Yes)")
    ax2.set_title(r"Dominance indicators: General $1+\ell$-ASD (green) vs $1+\ell$-ASD (red)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_ylim(-0.1, 1.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Limiting-case analysis (ℓ → 0⁺ and ℓ = 1)
# ---------------------------------------------------------------------------

def limiting_case_analysis(
    mu: float,
    sigma: float,
    n_ell: int = 10_000,
) -> Dict:
    """Evaluate score S(ℓ) = μ + σ²/(2ℓ) for ℓ → 0⁺ and ℓ = 1.

    As ℓ → 0, σ²/(2ℓ) → ∞: volatility dominates the ranking.
    At ℓ = 1: S(1) = μ + σ²/2  (ASSD-type score).

    Parameters
    ----------
    mu, sigma : Prospect parameters.
    n_ell     : Grid size.

    Returns
    -------
    Dict with ell_grid, scores, score_at_1, divergence_info.
    """
    ell_grid = np.linspace(ELL_MIN, 1.0, n_ell)
    scores = mu + sigma ** 2 / (2.0 * ell_grid)
    score_at_1 = mu + sigma ** 2 / 2.0
    return {
        "ell_grid": ell_grid,
        "scores": scores,
        "score_at_1": score_at_1,
        "score_near_0": scores[0],
        "mu": mu,
        "sigma": sigma,
    }


def plot_limiting_cases(
    assets: List[Dict],
    save_path: str = "results/limiting_cases.png",
) -> None:
    """Plot S_i(ℓ) for multiple assets showing limiting behavior."""
    ell_grid = np.linspace(ELL_MIN, 1.0, 5000)
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ["steelblue", "tomato", "green", "orange", "purple"]
    for idx, asset in enumerate(assets):
        mu, sigma, name = asset["mu"], asset["sigma"], asset["name"]
        s = mu + sigma ** 2 / (2.0 * ell_grid)
        ax.plot(ell_grid, s, color=colors[idx % len(colors)], lw=1.5, label=name)

    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$S_i(\ell) = \hat{\mu}_i + \hat{\sigma}_i^2 / (2\ell)$")
    ax.set_title(r"General $1+\ell$-ASD Score $S_i(\ell)$ vs $\ell$")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")
