"""
summary_stats.py
================
Computes Table 5 summary statistics for the five-asset empirical replication:
  - n_i: number of valid daily log-returns
  - μ̂_i: sample mean daily log-return
  - σ̂_i: sample std (denominator n_i-1)
  - Derived statistic: μ̂_i + σ̂_i²/2

Processes each asset independently (no cross-asset date alignment).

Custom — Context7 found no library equivalent (paper-specific Table 5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


# Paper reference values for validation
PAPER_TABLE5: Dict[str, Dict] = {
    "Gold":     {"n": 2182, "mu": 0.000644, "sigma": 0.010355, "derived": 0.000698},
    "Silver":   {"n": 2063, "mu": 0.000838, "sigma": 0.020720, "derived": 0.001052},
    "Brent":    {"n": 2581, "mu": 0.000190, "sigma": 0.024369, "derived": 0.000487},
    "Treasury": {"n": 2604, "mu": 0.000237, "sigma": 0.029493, "derived": 0.000672},
    "NASDAQ":   {"n": 2513, "mu": 0.000619, "sigma": 0.013910, "derived": 0.000716},
}


def compute_log_returns(levels: pd.Series) -> pd.Series:
    """Compute daily log-returns from a price-level series.

    r_t = log(R_t / R_{t-1})  for t = 2, ..., T.

    Parameters
    ----------
    levels : Sorted pd.Series of strictly positive price levels (index = date).

    Returns
    -------
    pd.Series of log-returns (length = len(levels) - 1).
    """
    levels = levels.sort_index()
    levels = levels[levels > 0].dropna()
    log_ret = np.log(levels / levels.shift(1)).dropna()
    return log_ret


def compute_asset_stats(log_returns: pd.Series) -> Dict[str, float]:
    """Compute per-asset summary statistics.

    Parameters
    ----------
    log_returns : pd.Series of daily log-returns.

    Returns
    -------
    Dict with keys: n, mu_hat, sigma_hat, derived.
    """
    r = log_returns.dropna().values.astype(np.float64)
    n = len(r)
    if n < 2:
        raise ValueError("Need at least 2 valid log-return observations.")
    mu_hat = np.mean(r)
    sigma_hat = np.std(r, ddof=1)          # sample std with n-1 denominator
    derived = mu_hat + sigma_hat ** 2 / 2.0
    return {
        "n": n,
        "mu_hat": mu_hat,
        "sigma_hat": sigma_hat,
        "derived": derived,
    }


def build_table5(
    data_dict: Dict[str, pd.Series],
    decimals: int = 6,
) -> pd.DataFrame:
    """Build Table 5 from a dictionary of {asset_name: levels_series}.

    Parameters
    ----------
    data_dict : Dict mapping asset name → pd.Series of daily price levels.
    decimals  : Number of decimal places for display.

    Returns
    -------
    pd.DataFrame with columns [n, mu_hat, sigma_hat, derived].
    """
    rows = []
    for name, levels in data_dict.items():
        log_ret = compute_log_returns(levels)
        stats = compute_asset_stats(log_ret)
        rows.append({
            "Asset": name,
            "n": stats["n"],
            "mu_hat": round(stats["mu_hat"], decimals),
            "sigma_hat": round(stats["sigma_hat"], decimals),
            "derived (mu+sigma²/2)": round(stats["derived"], decimals),
        })
    table = pd.DataFrame(rows).set_index("Asset")
    return table


def compare_to_paper(table: pd.DataFrame, tol_rel: float = 0.05) -> pd.DataFrame:
    """Compare Table 5 estimates to the paper's reference values.

    Parameters
    ----------
    table    : pd.DataFrame from build_table5.
    tol_rel  : Relative tolerance for flagging discrepancies.

    Returns
    -------
    pd.DataFrame with additional columns showing deviations.
    """
    rows = []
    for asset, ref in PAPER_TABLE5.items():
        if asset not in table.index:
            continue
        row = table.loc[asset]
        rows.append({
            "Asset": asset,
            "n_computed": row["n"],
            "n_paper": ref["n"],
            "mu_computed": row["mu_hat"],
            "mu_paper": ref["mu"],
            "mu_dev": row["mu_hat"] - ref["mu"],
            "sigma_computed": row["sigma_hat"],
            "sigma_paper": ref["sigma"],
            "sigma_dev": row["sigma_hat"] - ref["sigma"],
            "derived_computed": row["derived (mu+sigma²/2)"],
            "derived_paper": ref["derived"],
            "derived_dev": row["derived (mu+sigma²/2)"] - ref["derived"],
        })
    return pd.DataFrame(rows).set_index("Asset")


def stats_from_params(
    mu_hat: float,
    sigma_hat: float,
    n: Optional[int] = None,
) -> Dict[str, float]:
    """Return a stats dictionary from directly supplied parameters.

    Used when paper reference values are ingested directly.

    Parameters
    ----------
    mu_hat    : Sample mean log-return.
    sigma_hat : Sample std dev.
    n         : Number of observations (optional).

    Returns
    -------
    Dict with n, mu_hat, sigma_hat, derived.
    """
    return {
        "n": n,
        "mu_hat": float(mu_hat),
        "sigma_hat": float(sigma_hat),
        "derived": float(mu_hat + sigma_hat ** 2 / 2.0),
    }
