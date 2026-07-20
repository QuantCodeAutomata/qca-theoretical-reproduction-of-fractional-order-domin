"""
exp2_empirical.py
=================
Experiment 2: Empirical replication of Table 5 and Table 6.

Five asset classes: Gold, Silver, Brent Crude, 10Y Treasury, NASDAQ.
Daily log-returns over 2016-2025.

Outputs:
  - Table 5: summary statistics (n, μ̂, σ̂, μ̂+σ̂²/2)
  - Table 6: pairwise 1+ℓ-ASD minimal thresholds ℓ̂_ij^min
  - AFSD pairwise check (should show no pairs)
  - Comparison to paper reference values
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict

from data.data_loader import load_all_assets, get_paper_params_as_dataframe, PAPER_PARAMS
from src.summary_stats import (
    compute_log_returns, compute_asset_stats, build_table5,
    compare_to_paper, PAPER_TABLE5,
)
from src.thresholds import (
    compute_threshold, build_table6, afsd_pairwise,
    compare_table6_to_paper, dominance_intervals, PAPER_TABLE6,
)
from src.dominance_rules import afsd_rule, asd_1_plus_ell, EPS

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ASSET_NAMES = ["Gold", "Silver", "Brent", "Treasury", "NASDAQ"]


# ---------------------------------------------------------------------------
# Data loading and preparation
# ---------------------------------------------------------------------------

def load_and_prepare(use_paper_fallback: bool = False) -> Dict[str, Dict]:
    """Load levels, compute log-returns, and calculate per-asset statistics.

    Parameters
    ----------
    use_paper_fallback : If True, use paper reference parameters directly
                         (bypasses data loading entirely).

    Returns
    -------
    Dict: asset_name → dict with keys: log_returns, n, mu_hat, sigma_hat, derived.
    """
    if use_paper_fallback:
        print("  Using paper reference parameters (Table 5 fallback).")
        result = {}
        for name, p in PAPER_PARAMS.items():
            result[name] = {
                "log_returns": None,
                "n": p["n"],
                "mu_hat": p["mu"],
                "sigma_hat": p["sigma"],
                "derived": p["mu"] + p["sigma"] ** 2 / 2.0,
            }
        return result

    print("  Loading daily price levels from data sources...")
    levels_dict = load_all_assets()

    result = {}
    for name, levels in levels_dict.items():
        log_ret = compute_log_returns(levels)
        stats = compute_asset_stats(log_ret)
        result[name] = {
            "log_returns": log_ret,
            **stats,
        }
        print(f"  [{name}] n={stats['n']}, μ̂={stats['mu_hat']:.6f}, "
              f"σ̂={stats['sigma_hat']:.6f}, derived={stats['derived']:.6f}")

    return result


# ---------------------------------------------------------------------------
# Table 5 reproduction
# ---------------------------------------------------------------------------

def produce_table5(asset_stats: Dict[str, Dict]) -> pd.DataFrame:
    """Produce Table 5 from computed asset statistics."""
    rows = []
    for name in ASSET_NAMES:
        s = asset_stats[name]
        rows.append({
            "Asset": name,
            "n": s["n"],
            "mu_hat": round(s["mu_hat"], 6),
            "sigma_hat": round(s["sigma_hat"], 6),
            "derived (mu+sigma²/2)": round(s["derived"], 6),
        })
    return pd.DataFrame(rows).set_index("Asset")


def print_table5(table5: pd.DataFrame) -> None:
    """Pretty-print Table 5."""
    print("\n--- Table 5: Summary Statistics ---")
    print(table5.to_string())
    # Compare to paper
    print("\n--- Comparison to Paper Table 5 ---")
    for name in ASSET_NAMES:
        if name not in table5.index:
            continue
        row = table5.loc[name]
        ref = PAPER_TABLE5.get(name, {})
        if not ref:
            continue
        mu_dev = row["mu_hat"] - ref.get("mu", 0)
        sig_dev = row["sigma_hat"] - ref.get("sigma", 0)
        print(f"  {name}: Δμ={mu_dev:+.6f}, Δσ={sig_dev:+.6f}, "
              f"n_computed={row['n']} (paper={ref.get('n', 'N/A')})")


# ---------------------------------------------------------------------------
# AFSD benchmark
# ---------------------------------------------------------------------------

def run_afsd_check(asset_stats: Dict[str, Dict]) -> pd.DataFrame:
    """Run pairwise AFSD check and confirm no pairs are ranked."""
    print("\n--- AFSD Pairwise Check ---")
    mus = np.array([asset_stats[n]["mu_hat"] for n in ASSET_NAMES])
    sigmas = np.array([asset_stats[n]["sigma_hat"] for n in ASSET_NAMES])

    df = afsd_pairwise(ASSET_NAMES, mus, sigmas)
    n_afsd = df["AFSD"].sum()
    print(f"  AFSD pairs found: {n_afsd} (expected: 0)")
    if n_afsd > 0:
        print(df[df["AFSD"]])
    return df


# ---------------------------------------------------------------------------
# Table 6 reproduction
# ---------------------------------------------------------------------------

def produce_table6(asset_stats: Dict[str, Dict]) -> pd.DataFrame:
    """Produce Table 6 pairwise 1+ℓ-ASD threshold table."""
    mus = np.array([asset_stats[n]["mu_hat"] for n in ASSET_NAMES])
    sigmas = np.array([asset_stats[n]["sigma_hat"] for n in ASSET_NAMES])

    df = build_table6(ASSET_NAMES, mus, sigmas)
    return df


def print_table6(df: pd.DataFrame, asset_stats: Dict[str, Dict]) -> None:
    """Pretty-print Table 6 and compare to paper."""
    print("\n--- Table 6: Pairwise 1+ℓ-ASD Thresholds ---")
    admissible = df[df["label"] != "-"]
    for _, row in admissible.iterrows():
        print(f"  {row['dominator']} → {row['dominated']}: ℓ_min = {row['label']}")

    print("\n--- Comparison to Paper Table 6 ---")
    comparison = compare_table6_to_paper(df, PAPER_TABLE6)
    print(comparison.to_string())

    # Dominance interval statements
    print("\n--- Dominance Interval Statements ---")
    intervals = dominance_intervals(df)
    for stmt in intervals:
        print(f"  {stmt['statement']}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_table5_comparison(
    computed: pd.DataFrame,
    save_path: str,
) -> None:
    """Bar chart comparing computed vs paper μ̂ and σ̂ per asset."""
    assets = [a for a in ASSET_NAMES if a in computed.index and a in PAPER_TABLE5]
    mu_comp = [computed.loc[a, "mu_hat"] for a in assets]
    mu_paper = [PAPER_TABLE5[a]["mu"] for a in assets]
    sig_comp = [computed.loc[a, "sigma_hat"] for a in assets]
    sig_paper = [PAPER_TABLE5[a]["sigma"] for a in assets]

    x = np.arange(len(assets))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # μ comparison
    ax = axes[0]
    ax.bar(x - width / 2, mu_comp, width, label="Computed", color="steelblue", alpha=0.8)
    ax.bar(x + width / 2, mu_paper, width, label="Paper", color="tomato", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(assets, rotation=15)
    ax.set_ylabel(r"$\hat{\mu}$ (daily log-return mean)")
    ax.set_title(r"Table 5: $\hat{\mu}$ Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # σ comparison
    ax = axes[1]
    ax.bar(x - width / 2, sig_comp, width, label="Computed", color="steelblue", alpha=0.8)
    ax.bar(x + width / 2, sig_paper, width, label="Paper", color="tomato", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(assets, rotation=15)
    ax.set_ylabel(r"$\hat{\sigma}$ (daily log-return std)")
    ax.set_title(r"Table 5: $\hat{\sigma}$ Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_threshold_heatmap(
    df_table6: pd.DataFrame,
    save_path: str,
) -> None:
    """Heatmap of pairwise thresholds."""
    n = len(ASSET_NAMES)
    matrix = np.full((n, n), np.nan)
    idx_map = {name: i for i, name in enumerate(ASSET_NAMES)}

    for _, row in df_table6.iterrows():
        i = idx_map.get(row["dominator"])
        j = idx_map.get(row["dominated"])
        if i is not None and j is not None and row["ell_min"] is not None:
            matrix[i, j] = row["ell_min"]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label=r"$\hat{\ell}_{ij}^{min}$")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(ASSET_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(ASSET_NAMES)
    ax.set_xlabel("Dominated Asset (j)")
    ax.set_ylabel("Dominating Asset (i)")
    ax.set_title(r"Table 6: Pairwise $1+\ell$-ASD Thresholds $\hat{\ell}_{ij}^{min}$")

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val = matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=8, color="black")
            elif i != j:
                ax.text(j, i, "-", ha="center", va="center",
                        fontsize=10, color="grey")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(use_paper_fallback: bool = False):
    print("=" * 70)
    print("Experiment 2: Empirical Table 5 and Table 6 Replication")
    print("=" * 70)

    # Load data
    print("\n[Step 1] Loading and preparing data...")
    asset_stats = load_and_prepare(use_paper_fallback=use_paper_fallback)

    # Table 5
    print("\n[Step 2] Computing Table 5 statistics...")
    table5 = produce_table5(asset_stats)
    print_table5(table5)
    table5.to_csv(RESULTS_DIR / "exp2_table5.csv")

    # AFSD check
    print("\n[Step 3] AFSD pairwise check...")
    df_afsd = run_afsd_check(asset_stats)
    df_afsd.to_csv(RESULTS_DIR / "exp2_afsd_check.csv")

    # Table 6
    print("\n[Step 4] Computing Table 6 thresholds...")
    df_table6 = produce_table6(asset_stats)
    print_table6(df_table6, asset_stats)
    df_table6.to_csv(RESULTS_DIR / "exp2_table6.csv")

    # Comparison to paper
    comparison = compare_table6_to_paper(df_table6, PAPER_TABLE6)
    comparison.to_csv(RESULTS_DIR / "exp2_table6_comparison.csv")

    # Plots
    print("\n[Step 5] Generating plots...")
    plot_table5_comparison(table5, str(RESULTS_DIR / "exp2_table5_comparison.png"))
    plot_threshold_heatmap(df_table6, str(RESULTS_DIR / "exp2_table6_heatmap.png"))

    print("\n" + "=" * 70)
    print("Experiment 2 Complete. Files saved to results/")
    print("=" * 70)

    return {
        "asset_stats": asset_stats,
        "table5": table5,
        "table6": df_table6,
        "afsd": df_afsd,
        "comparison": comparison,
    }


if __name__ == "__main__":
    # Try real data first; fall back to paper params if needed
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-params", action="store_true",
                        help="Use paper reference parameters instead of downloading data")
    args = parser.parse_args()
    main(use_paper_fallback=args.paper_params)
