"""
thresholds.py
=============
Computes pairwise minimal dominance thresholds ℓ̂_ij^min for Table 6.

For each ordered pair (i, j):
  Δμ_ij   = μ̂_i - μ̂_j
  Δσ²_ij  = σ̂_j² - σ̂_i²

  Decision logic:
    1. If σ̂_i > σ̂_j  → no 1+ℓ-ASD dominance for any ℓ ∈ (0,1]  → '-'
    2. If σ̂_i ≈ σ̂_j  → dominance iff μ̂_i > μ̂_j, valid for all ℓ ∈ (0,1]
    3. If σ̂_i < σ̂_j AND μ̂_i ≤ μ̂_j → no dominance → '-'
    4. If σ̂_i < σ̂_j AND μ̂_i > μ̂_j → compute threshold:
         ℓ̂_ij^min = min{1, (σ̂_j² - σ̂_i²) / [2(μ̂_i - μ̂_j)]}

Paper target thresholds (Table 6):
  Gold over Brent    0.535923
  Gold over Treasury 0.936849
  Silver over Brent  0.126958
  Silver over Treasury 0.366464
  NASDAQ over Brent  0.466620
  NASDAQ over Treasury 0.885265

Custom — Context7 found no library equivalent (paper-specific Table 6).
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Paper reference values for Table 6
PAPER_TABLE6: Dict[Tuple[str, str], float] = {
    ("Gold", "Brent"):      0.535923,
    ("Gold", "Treasury"):   0.936849,
    ("Silver", "Brent"):    0.126958,
    ("Silver", "Treasury"): 0.366464,
    ("NASDAQ", "Brent"):    0.466620,
    ("NASDAQ", "Treasury"): 0.885265,
}

EPS_THRESHOLD = 1e-12


def compute_threshold(
    mu_i: float,
    sigma_i: float,
    mu_j: float,
    sigma_j: float,
    tol: float = EPS_THRESHOLD,
) -> Optional[float]:
    """Compute the minimal 1+ℓ-ASD threshold for ordered pair (i dominates j).

    ℓ̂_ij^min = min{1, (σ̂_j² - σ̂_i²) / [2(μ̂_i - μ̂_j)]}

    Returns None if pair is inadmissible (no ℓ ∈ (0,1] works).

    Parameters
    ----------
    mu_i, sigma_i : Parameters of the dominating asset i.
    mu_j, sigma_j : Parameters of the dominated asset j.
    tol            : Numerical tolerance.

    Returns
    -------
    Threshold in (0, 1] or None.
    """
    delta_mu = mu_i - mu_j
    delta_sigma2 = sigma_j ** 2 - sigma_i ** 2

    # Case 1: σ_i > σ_j — cannot dominate under 1+ℓ-ASD
    if sigma_i > sigma_j + tol:
        return None

    # Case 2: σ_i ≈ σ_j — dominance iff μ_i > μ_j (all ℓ)
    if abs(sigma_i - sigma_j) <= tol:
        if delta_mu > tol:
            return 0.0   # Dominates for all ℓ ∈ (0,1]; threshold = 0+ effectively
        return None

    # Case 3: σ_i < σ_j — need μ_i > μ_j
    if delta_mu <= tol:
        return None

    # Case 4: Standard threshold
    raw_threshold = delta_sigma2 / (2.0 * delta_mu)
    if raw_threshold <= 0:
        return None
    if raw_threshold > 1.0 + tol:
        return None
    return float(min(1.0, raw_threshold))


def build_table6(
    asset_names: List[str],
    mu_hats: np.ndarray,
    sigma_hats: np.ndarray,
    tol: float = EPS_THRESHOLD,
) -> pd.DataFrame:
    """Build Table 6 pairwise threshold matrix.

    Parameters
    ----------
    asset_names : List of N asset names.
    mu_hats     : Mean log-returns (N,).
    sigma_hats  : Volatilities (N,).
    tol         : Numerical tolerance.

    Returns
    -------
    pd.DataFrame with rows/columns = asset names; entries are thresholds or '-'.
    """
    n = len(asset_names)
    mu_hats = np.asarray(mu_hats, dtype=np.float64)
    sigma_hats = np.asarray(sigma_hats, dtype=np.float64)

    records = []
    for i, j in itertools.permutations(range(n), 2):
        thresh = compute_threshold(
            mu_hats[i], sigma_hats[i],
            mu_hats[j], sigma_hats[j],
            tol,
        )
        if thresh == 0.0:
            label = "all ℓ"
        elif thresh is not None:
            label = f"{thresh:.6f}"
        else:
            label = "-"

        records.append({
            "dominator": asset_names[i],
            "dominated": asset_names[j],
            "ell_min": thresh,
            "label": label,
        })

    df = pd.DataFrame(records)
    return df


def afsd_pairwise(
    asset_names: List[str],
    mu_hats: np.ndarray,
    sigma_hats: np.ndarray,
    tol: float = EPS_THRESHOLD,
) -> pd.DataFrame:
    """Compute AFSD pairwise results: μ_i > μ_j AND σ_i ≈ σ_j.

    Parameters
    ----------
    asset_names : List of N asset names.
    mu_hats     : Mean log-returns (N,).
    sigma_hats  : Volatilities (N,).
    tol         : Numerical tolerance.

    Returns
    -------
    pd.DataFrame with pair results.
    """
    n = len(asset_names)
    mu_hats = np.asarray(mu_hats, dtype=np.float64)
    sigma_hats = np.asarray(sigma_hats, dtype=np.float64)

    records = []
    for i, j in itertools.permutations(range(n), 2):
        dominates = (
            mu_hats[i] > mu_hats[j] + tol
            and abs(sigma_hats[i] - sigma_hats[j]) <= tol
        )
        records.append({
            "dominator": asset_names[i],
            "dominated": asset_names[j],
            "AFSD": dominates,
        })
    return pd.DataFrame(records)


def compare_table6_to_paper(
    df: pd.DataFrame,
    paper_ref: Dict[Tuple[str, str], float] = PAPER_TABLE6,
    tol_abs: float = 0.01,
) -> pd.DataFrame:
    """Compare computed Table 6 thresholds to paper reference values.

    Parameters
    ----------
    df        : DataFrame from build_table6.
    paper_ref : Reference thresholds from PAPER_TABLE6.
    tol_abs   : Acceptable absolute deviation.

    Returns
    -------
    Comparison DataFrame.
    """
    rows = []
    for (dom, dominated), ref_val in paper_ref.items():
        match = df[(df["dominator"] == dom) & (df["dominated"] == dominated)]
        if match.empty:
            rows.append({
                "Pair": f"{dom} → {dominated}",
                "computed": None,
                "paper": ref_val,
                "deviation": None,
                "within_tol": False,
            })
            continue
        computed = match.iloc[0]["ell_min"]
        dev = abs(computed - ref_val) if computed is not None else None
        rows.append({
            "Pair": f"{dom} → {dominated}",
            "computed": computed,
            "paper": ref_val,
            "deviation": dev,
            "within_tol": dev is not None and dev <= tol_abs,
        })
    return pd.DataFrame(rows).set_index("Pair")


def dominance_intervals(df: pd.DataFrame) -> List[Dict]:
    """Extract human-readable dominance interval statements from Table 6 DataFrame.

    Parameters
    ----------
    df : DataFrame from build_table6.

    Returns
    -------
    List of dicts with dominator, dominated, interval string.
    """
    results = []
    for _, row in df.iterrows():
        if row["label"] == "-":
            continue
        dom, dominated = row["dominator"], row["dominated"]
        thresh = row["ell_min"]
        if thresh == 0.0:
            interval = "ℓ ∈ (0, 1]"
        else:
            interval = f"ℓ ∈ [{thresh:.6f}, 1]"
        results.append({
            "dominator": dom,
            "dominated": dominated,
            "ell_min": thresh,
            "interval": interval,
            "statement": f"{dom} preferred to {dominated} for {interval}",
        })
    return results
