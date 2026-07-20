"""
general_asd.py
==============
Implements General 1+ℓ-ASD multi-asset selection framework (Experiment 3).

Score: S_i(ℓ) = μ̂_i + σ̂_i²/(2ℓ)
Pairwise rule: i dominates j iff S_i(ℓ) > S_j(ℓ),
               or S_i(ℓ) = S_j(ℓ) and σ̂_i < σ̂_j.

Key outputs:
  - Winner-by-ℓ schedule over ℓ ∈ (0, 1]
  - Pairwise crossing points
  - Score plots

Paper expected result: Treasury optimal for small ℓ, Silver for larger ℓ,
main breakpoint near ℓ ≈ 0.366464.

Custom — Context7 found no library equivalent (paper-specific general ASD).
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dominance_rules import (
    score_array,
    general_asd_1_plus_ell,
    asd_1_plus_ell,
    EPS,
    ELL_MIN,
)


# ---------------------------------------------------------------------------
# Core score function
# ---------------------------------------------------------------------------

def general_score(mu: float, sigma: float, ell: float) -> float:
    """Compute S_i(ℓ) = μ + σ²/(2ℓ) for a single ℓ value.

    Parameters
    ----------
    mu, sigma : Asset parameters.
    ell       : Fractional parameter ℓ ∈ (0, 1].

    Returns
    -------
    Float score.
    """
    if not (0 < ell <= 1):
        raise ValueError(f"ell must be in (0, 1]; got {ell}")
    return float(mu + sigma ** 2 / (2.0 * ell))


# ---------------------------------------------------------------------------
# Pairwise score crossing point
# ---------------------------------------------------------------------------

def pairwise_crossing(
    mu_i: float,
    sigma_i: float,
    mu_j: float,
    sigma_j: float,
) -> Optional[float]:
    """Compute the ℓ value where S_i(ℓ) = S_j(ℓ).

    S_i(ℓ) = S_j(ℓ)  ⟺  μ_i - μ_j = (σ_j² - σ_i²) / (2ℓ)
                       ⟺  ℓ = (σ_j² - σ_i²) / [2(μ_i - μ_j)]

    Parameters
    ----------
    mu_i, sigma_i : Parameters for asset i.
    mu_j, sigma_j : Parameters for asset j.

    Returns
    -------
    Crossing ℓ* ∈ (0, 1], or None if no crossing in this interval.
    """
    delta_mu = mu_i - mu_j
    delta_sigma2 = sigma_j ** 2 - sigma_i ** 2

    if abs(delta_mu) < EPS:
        # Equal means: scores differ only by volatility term → same for all ℓ if σ_i=σ_j
        return None if abs(delta_sigma2) < EPS else None  # diverge: no crossing

    ell_cross = delta_sigma2 / (2.0 * delta_mu)
    if 0 < ell_cross <= 1.0:
        return float(ell_cross)
    return None


# ---------------------------------------------------------------------------
# Winner-by-ℓ schedule
# ---------------------------------------------------------------------------

def winner_by_ell(
    names: List[str],
    mus: np.ndarray,
    sigmas: np.ndarray,
    ell_grid: np.ndarray,
    tol: float = EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the winning asset index at each ℓ value on the grid.

    At each ℓ, the winner is the asset with highest S_i(ℓ);
    ties broken by lower σ.

    Parameters
    ----------
    names     : List of N asset names.
    mus       : Mean log-returns (N,).
    sigmas    : Volatilities (N,).
    ell_grid  : Array of ℓ values.
    tol       : Equality tolerance.

    Returns
    -------
    (winner_indices, winner_names) arrays of length len(ell_grid).
    """
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    ell_grid = np.asarray(ell_grid, dtype=np.float64)
    n_assets = len(names)
    n_ell = len(ell_grid)

    # Scores matrix: shape (n_assets, n_ell)
    scores = np.zeros((n_assets, n_ell))
    for idx in range(n_assets):
        scores[idx] = score_array(mus[idx], sigmas[idx], ell_grid)

    winner_indices = np.zeros(n_ell, dtype=int)
    for k in range(n_ell):
        s = scores[:, k]
        max_s = np.max(s)
        tied = np.where(s >= max_s - tol)[0]
        if len(tied) == 1:
            winner_indices[k] = tied[0]
        else:
            # Tie-break: lowest σ
            winner_indices[k] = tied[np.argmin(sigmas[tied])]

    winner_names = np.array([names[i] for i in winner_indices])
    return winner_indices, winner_names


def find_breakpoints(
    names: List[str],
    mus: np.ndarray,
    sigmas: np.ndarray,
) -> List[float]:
    """Find all pairwise score-crossing points in (0, 1].

    Parameters
    ----------
    names  : Asset names.
    mus    : Mean log-returns (N,).
    sigmas : Volatilities (N,).

    Returns
    -------
    Sorted list of unique crossing points in (0, 1].
    """
    breakpoints = []
    for i, j in itertools.combinations(range(len(names)), 2):
        cp = pairwise_crossing(mus[i], sigmas[i], mus[j], sigmas[j])
        if cp is not None:
            breakpoints.append(cp)
    return sorted(set(breakpoints))


def build_winner_schedule(
    names: List[str],
    mus: np.ndarray,
    sigmas: np.ndarray,
    breakpoints: List[float],
    tol: float = EPS,
) -> List[Dict]:
    """Derive the exact winner-by-ℓ schedule from breakpoints.

    Tests a representative point in each sub-interval.

    Parameters
    ----------
    names       : Asset names.
    mus         : Mean log-returns (N,).
    sigmas      : Volatilities (N,).
    breakpoints : Sorted list of crossings in (0, 1].
    tol         : Equality tolerance.

    Returns
    -------
    List of dicts: {interval, ell_test, winner, winner_idx}.
    """
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)

    # Add boundary points
    bounds = sorted(set([ELL_MIN] + breakpoints + [1.0]))
    schedule = []

    for k in range(len(bounds) - 1):
        lo, hi = bounds[k], bounds[k + 1]
        ell_test = (lo + hi) / 2.0
        _, winner_arr = winner_by_ell(names, mus, sigmas, np.array([ell_test]), tol)
        winner = winner_arr[0]
        winner_idx = names.index(winner)
        schedule.append({
            "interval_lo": lo,
            "interval_hi": hi,
            "ell_test": ell_test,
            "winner": winner,
            "winner_idx": winner_idx,
        })

    # Also check exact breakpoints
    for bp in breakpoints:
        _, winner_arr = winner_by_ell(names, mus, sigmas, np.array([bp]), tol)
        winner = winner_arr[0]
        winner_idx = names.index(winner)
        schedule.append({
            "interval_lo": bp,
            "interval_hi": bp,
            "ell_test": bp,
            "winner": winner,
            "winner_idx": winner_idx,
        })

    return sorted(schedule, key=lambda x: x["ell_test"])


def pairwise_general_dominance_matrix(
    names: List[str],
    mus: np.ndarray,
    sigmas: np.ndarray,
    ell: float,
    tol: float = EPS,
) -> pd.DataFrame:
    """Build N×N pairwise general 1+ℓ-ASD dominance matrix at a given ℓ.

    D[i, j] = True means asset i general-1+ℓ-ASD-dominates asset j.

    Parameters
    ----------
    names  : Asset names.
    mus    : Mean log-returns (N,).
    sigmas : Volatilities (N,).
    ell    : Fractional parameter.
    tol    : Numerical tolerance.

    Returns
    -------
    pd.DataFrame with boolean entries.
    """
    n = len(names)
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)

    D = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = general_asd_1_plus_ell(
                    mus[i], sigmas[i], mus[j], sigmas[j], ell, tol
                )
    return pd.DataFrame(D, index=names, columns=names)


def pairwise_asd_dominance_matrix(
    names: List[str],
    mus: np.ndarray,
    sigmas: np.ndarray,
    ell: float,
    tol: float = EPS,
) -> pd.DataFrame:
    """Build N×N pairwise 1+ℓ-ASD dominance matrix at a given ℓ.

    Parameters
    ----------
    names  : Asset names.
    mus    : Mean log-returns (N,).
    sigmas : Volatilities (N,).
    ell    : Fractional parameter.
    tol    : Numerical tolerance.

    Returns
    -------
    pd.DataFrame with boolean entries.
    """
    n = len(names)
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)

    D = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = asd_1_plus_ell(
                    mus[i], sigmas[i], mus[j], sigmas[j], ell, tol
                )
    return pd.DataFrame(D, index=names, columns=names)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_scores(
    names: List[str],
    mus: np.ndarray,
    sigmas: np.ndarray,
    breakpoints: Optional[List[float]] = None,
    winner_indices: Optional[np.ndarray] = None,
    ell_grid: Optional[np.ndarray] = None,
    save_path: str = "results/general_asd_scores.png",
) -> None:
    """Plot S_i(ℓ) for all assets over ℓ ∈ (0,1], marking crossings.

    Parameters
    ----------
    names          : Asset names.
    mus            : Mean log-returns (N,).
    sigmas         : Volatilities (N,).
    breakpoints    : Score-crossing ℓ values to mark.
    winner_indices : Array from winner_by_ell (for background coloring).
    ell_grid       : ℓ grid for scores; defaults to linspace(1e-6, 1, 10000).
    save_path      : Output path for the figure.
    """
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    if ell_grid is None:
        ell_grid = np.linspace(ELL_MIN, 1.0, 10_000)

    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]
    fig, ax = plt.subplots(figsize=(11, 6))

    for idx, name in enumerate(names):
        s = score_array(mus[idx], sigmas[idx], ell_grid)
        ax.plot(ell_grid, s, color=colors[idx % len(colors)], lw=2.0, label=name)

    if breakpoints:
        for bp in breakpoints:
            ax.axvline(bp, color="grey", lw=1.0, linestyle=":", alpha=0.7)
            ax.text(bp, ax.get_ylim()[0], f"{bp:.3f}", ha="center",
                    fontsize=7, color="grey", va="bottom")

    ax.set_xlabel(r"$\ell$", fontsize=13)
    ax.set_ylabel(r"$S_i(\ell) = \hat{\mu}_i + \hat{\sigma}_i^2/(2\ell)$", fontsize=12)
    ax.set_title(r"General $1+\ell$-ASD Score $S_i(\ell)$ vs $\ell$ — Five Asset Classes",
                 fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_winner_schedule(
    ell_grid: np.ndarray,
    winner_indices: np.ndarray,
    names: List[str],
    breakpoints: Optional[List[float]] = None,
    save_path: str = "results/general_asd_winner.png",
) -> None:
    """Step plot showing the winning asset by ℓ value.

    Parameters
    ----------
    ell_grid       : Array of ℓ values.
    winner_indices : Winning asset index at each ℓ.
    names          : Asset names.
    breakpoints    : ℓ values of score crossings.
    save_path      : Output path.
    """
    n_assets = len(names)
    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0"]

    fig, ax = plt.subplots(figsize=(11, 4))

    # Draw colored bands for each winning asset
    current = winner_indices[0]
    start = ell_grid[0]
    for k in range(1, len(ell_grid)):
        if winner_indices[k] != current or k == len(ell_grid) - 1:
            end = ell_grid[k]
            ax.axvspan(start, end, alpha=0.3, color=colors[current % n_assets],
                       label=names[current] if start == ell_grid[0] else "")
            start = end
            current = winner_indices[k]

    if breakpoints:
        for bp in breakpoints:
            ax.axvline(bp, color="black", lw=1.0, linestyle="--", alpha=0.5)
            ax.text(bp, 0.5, f"ℓ={bp:.3f}", ha="center", va="center",
                    fontsize=7, transform=ax.get_xaxis_transform())

    ax.set_yticks(range(n_assets))
    ax.set_yticklabels(names)

    # Step plot
    ax.step(ell_grid, winner_indices, where="post", color="black", lw=1.5)
    ax.set_xlabel(r"$\ell$", fontsize=13)
    ax.set_ylabel("Winning Asset", fontsize=12)
    ax.set_title(r"Optimal Asset under General $1+\ell$-ASD as function of $\ell$", fontsize=13)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, n_assets - 0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")
