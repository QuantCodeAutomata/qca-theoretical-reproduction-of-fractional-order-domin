"""
exp3_general_asd.py
===================
Experiment 3: General 1+ℓ-ASD Multi-Asset Selection over ℓ ∈ (0,1].

Uses the five-asset empirical parameters (Table 5 reference) to:
  - Compute S_i(ℓ) = μ̂_i + σ̂_i²/(2ℓ) for each asset
  - Derive the winner-by-ℓ schedule
  - Reproduce the paper's expected outcome: Treasury optimal for small ℓ,
    Silver optimal for larger ℓ, with breakpoint near 0.366464
  - Compare general 1+ℓ-ASD vs original 1+ℓ-ASD at selected ℓ values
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
from typing import Dict, List

from data.data_loader import PAPER_PARAMS
from src.general_asd import (
    general_score, pairwise_crossing, winner_by_ell,
    find_breakpoints, build_winner_schedule,
    pairwise_general_dominance_matrix, pairwise_asd_dominance_matrix,
    plot_scores, plot_winner_schedule,
)
from src.dominance_rules import score_array, ELL_MIN, EPS

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ASSET_NAMES = ["Gold", "Silver", "Brent", "Treasury", "NASDAQ"]
# Paper reference Table 5 parameters
MU_HATS = np.array([
    PAPER_PARAMS["Gold"]["mu"],
    PAPER_PARAMS["Silver"]["mu"],
    PAPER_PARAMS["Brent"]["mu"],
    PAPER_PARAMS["Treasury"]["mu"],
    PAPER_PARAMS["NASDAQ"]["mu"],
])
SIGMA_HATS = np.array([
    PAPER_PARAMS["Gold"]["sigma"],
    PAPER_PARAMS["Silver"]["sigma"],
    PAPER_PARAMS["Brent"]["sigma"],
    PAPER_PARAMS["Treasury"]["sigma"],
    PAPER_PARAMS["NASDAQ"]["sigma"],
])


# ---------------------------------------------------------------------------
# Section 1: Score profiles
# ---------------------------------------------------------------------------

def compute_score_profiles(ell_grid: np.ndarray) -> pd.DataFrame:
    """Compute S_i(ℓ) for all assets over the ℓ grid.

    Parameters
    ----------
    ell_grid : Array of ℓ values.

    Returns
    -------
    pd.DataFrame with assets as columns and ℓ values as index.
    """
    data = {}
    for idx, name in enumerate(ASSET_NAMES):
        data[name] = score_array(MU_HATS[idx], SIGMA_HATS[idx], ell_grid)
    return pd.DataFrame(data, index=ell_grid)


# ---------------------------------------------------------------------------
# Section 2: Pairwise crossings
# ---------------------------------------------------------------------------

def compute_all_crossings() -> pd.DataFrame:
    """Find all pairwise score-crossing points in (0,1]."""
    records = []
    for i, ni in enumerate(ASSET_NAMES):
        for j, nj in enumerate(ASSET_NAMES):
            if i >= j:
                continue
            cp = pairwise_crossing(
                MU_HATS[i], SIGMA_HATS[i],
                MU_HATS[j], SIGMA_HATS[j],
            )
            records.append({
                "Asset_i": ni,
                "Asset_j": nj,
                "crossing_ell": cp,
                "in_unit_interval": cp is not None,
            })
    df = pd.DataFrame(records)
    print("\n--- Pairwise Score Crossings ℓ* ∈ (0,1] ---")
    for _, row in df[df["in_unit_interval"]].iterrows():
        print(f"  {row['Asset_i']} ↔ {row['Asset_j']}: ℓ* = {row['crossing_ell']:.6f}")
    return df


# ---------------------------------------------------------------------------
# Section 3: Winner-by-ℓ schedule
# ---------------------------------------------------------------------------

def run_winner_analysis(ell_grid: np.ndarray) -> Dict:
    """Compute the winner-by-ℓ schedule and validate against paper."""
    winner_idx, winner_names = winner_by_ell(
        ASSET_NAMES, MU_HATS, SIGMA_HATS, ell_grid
    )
    breakpoints = find_breakpoints(ASSET_NAMES, MU_HATS, SIGMA_HATS)
    schedule = build_winner_schedule(ASSET_NAMES, MU_HATS, SIGMA_HATS, breakpoints)

    print("\n--- Winner-by-ℓ Schedule ---")
    print(f"  Breakpoints in (0,1]: {[f'{b:.6f}' for b in breakpoints]}")
    seen_intervals = set()
    for item in schedule:
        key = (round(item["interval_lo"], 6), round(item["interval_hi"], 6))
        if key not in seen_intervals and item["interval_lo"] != item["interval_hi"]:
            seen_intervals.add(key)
            lo_str = f"{item['interval_lo']:.6f}"
            hi_str = f"{item['interval_hi']:.6f}"
            print(f"  ℓ ∈ ({lo_str}, {hi_str}): winner = {item['winner']}")

    # Validate paper prediction
    main_breakpoint = next(
        (bp for bp in breakpoints if 0.35 <= bp <= 0.40), None
    )
    print(f"\n  Main breakpoint near 0.366464: {main_breakpoint}")

    # Check Treasury wins for small ℓ and Silver for larger ℓ
    test_ell_small = 0.1
    _, w_small = winner_by_ell(ASSET_NAMES, MU_HATS, SIGMA_HATS, np.array([test_ell_small]))
    test_ell_large = 0.8
    _, w_large = winner_by_ell(ASSET_NAMES, MU_HATS, SIGMA_HATS, np.array([test_ell_large]))
    print(f"  Winner at ℓ={test_ell_small}: {w_small[0]} (expected: Treasury)")
    print(f"  Winner at ℓ={test_ell_large}: {w_large[0]} (expected: Silver)")

    return {
        "ell_grid": ell_grid,
        "winner_idx": winner_idx,
        "winner_names": winner_names,
        "breakpoints": breakpoints,
        "schedule": schedule,
        "main_breakpoint": main_breakpoint,
        "winner_small_ell": w_small[0],
        "winner_large_ell": w_large[0],
    }


# ---------------------------------------------------------------------------
# Section 4: Pairwise dominance matrices at selected ℓ values
# ---------------------------------------------------------------------------

def run_pairwise_matrices(ell_values: List[float]) -> Dict:
    """Compute general and original 1+ℓ-ASD dominance matrices at selected ℓ."""
    results = {}
    for ell in ell_values:
        gen_mat = pairwise_general_dominance_matrix(ASSET_NAMES, MU_HATS, SIGMA_HATS, ell)
        asd_mat = pairwise_asd_dominance_matrix(ASSET_NAMES, MU_HATS, SIGMA_HATS, ell)

        gen_count = gen_mat.values.sum()
        asd_count = asd_mat.values.sum()

        print(f"\n--- ℓ = {ell} ---")
        print(f"  General 1+ℓ-ASD pairs ranked: {gen_count}")
        print(f"  Original 1+ℓ-ASD pairs ranked: {asd_count}")
        print("  General 1+ℓ-ASD matrix:")
        print(gen_mat.to_string())

        gen_mat.to_csv(RESULTS_DIR / f"exp3_gen_asd_matrix_ell{ell:.2f}.csv")
        asd_mat.to_csv(RESULTS_DIR / f"exp3_asd_matrix_ell{ell:.2f}.csv")

        results[ell] = {
            "general": gen_mat,
            "asd": asd_mat,
            "gen_count": gen_count,
            "asd_count": asd_count,
        }
    return results


# ---------------------------------------------------------------------------
# Section 5: Comprehensive comparison
# ---------------------------------------------------------------------------

def run_tractability_comparison(ell_grid: np.ndarray) -> pd.DataFrame:
    """Compare number of pairs ranked by general vs original 1+ℓ-ASD across ℓ."""
    n_gen = []
    n_asd = []
    sample_ells = ell_grid[::100]  # Every 100th point for efficiency

    for ell in sample_ells:
        gen_mat = pairwise_general_dominance_matrix(ASSET_NAMES, MU_HATS, SIGMA_HATS, ell)
        asd_mat = pairwise_asd_dominance_matrix(ASSET_NAMES, MU_HATS, SIGMA_HATS, ell)
        n_gen.append(gen_mat.values.sum())
        n_asd.append(asd_mat.values.sum())

    df = pd.DataFrame({
        "ell": sample_ells,
        "general_asd_pairs": n_gen,
        "original_asd_pairs": n_asd,
    })
    return df


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_pairwise_comparison(
    df_comparison: pd.DataFrame,
    save_path: str,
) -> None:
    """Plot number of ranked pairs by rule across ℓ."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df_comparison["ell"], df_comparison["general_asd_pairs"],
            lw=2, color="green", label="General 1+ℓ-ASD")
    ax.plot(df_comparison["ell"], df_comparison["original_asd_pairs"],
            lw=2, color="steelblue", linestyle="--", label="Original 1+ℓ-ASD")
    ax.set_xlabel(r"$\ell$", fontsize=13)
    ax.set_ylabel("Number of Ranked Pairs", fontsize=12)
    ax.set_title(r"Tractability: Pairs Ranked by General $1+\ell$-ASD vs $1+\ell$-ASD",
                 fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_scores_at_breakpoint(
    breakpoint: float,
    save_path: str,
) -> None:
    """Plot scores near the Silver-Treasury breakpoint."""
    ell_zoom = np.linspace(max(ELL_MIN, breakpoint - 0.15), min(1.0, breakpoint + 0.15), 1000)

    colors = {"Gold": "#FFD700", "Silver": "#C0C0C0",
              "Brent": "#8B4513", "Treasury": "#1E90FF", "NASDAQ": "#FF6347"}

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, name in enumerate(ASSET_NAMES):
        s = score_array(MU_HATS[idx], SIGMA_HATS[idx], ell_zoom)
        color = list(colors.values())[idx]
        ax.plot(ell_zoom, s, lw=2.0, label=name, color=color)

    ax.axvline(breakpoint, color="black", lw=1.5, linestyle="--",
               label=f"Breakpoint ℓ={breakpoint:.4f}")
    ax.set_xlabel(r"$\ell$", fontsize=13)
    ax.set_ylabel(r"$S_i(\ell)$", fontsize=12)
    ax.set_title(r"Score profiles near Silver-Treasury crossing", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(use_paper_params: bool = True):
    print("=" * 70)
    print("Experiment 3: General 1+ℓ-ASD Multi-Asset Selection")
    print("=" * 70)

    print(f"\nUsing {'paper reference' if use_paper_params else 'computed'} parameters.")
    print("\nAsset parameters (Table 5 reference):")
    for i, name in enumerate(ASSET_NAMES):
        print(f"  {name}: μ̂={MU_HATS[i]:.6f}, σ̂={SIGMA_HATS[i]:.6f}")

    ell_grid = np.linspace(ELL_MIN, 1.0, 10_000)

    # 1. Score profiles
    print("\n[Step 1] Computing score profiles S_i(ℓ)...")
    scores_df = compute_score_profiles(ell_grid)
    scores_df.to_csv(RESULTS_DIR / "exp3_score_profiles.csv")

    # 2. Pairwise crossings
    print("\n[Step 2] Finding pairwise score crossings...")
    df_crossings = compute_all_crossings()
    df_crossings.to_csv(RESULTS_DIR / "exp3_crossings.csv")

    # 3. Winner schedule
    print("\n[Step 3] Deriving winner-by-ℓ schedule...")
    winner_results = run_winner_analysis(ell_grid)

    # 4. Pairwise dominance matrices at selected ℓ
    print("\n[Step 4] Pairwise dominance matrices at representative ℓ values...")
    ell_sample = [0.1, 0.25, 0.5, 0.75, 1.0]
    matrix_results = run_pairwise_matrices(ell_sample)

    # 5. Tractability comparison
    print("\n[Step 5] Tractability comparison across ℓ...")
    df_compare = run_tractability_comparison(ell_grid)
    df_compare.to_csv(RESULTS_DIR / "exp3_tractability.csv")

    # 6. Plots
    print("\n[Step 6] Generating plots...")
    plot_scores(
        ASSET_NAMES, MU_HATS, SIGMA_HATS,
        breakpoints=winner_results["breakpoints"],
        ell_grid=ell_grid,
        save_path=str(RESULTS_DIR / "exp3_scores.png"),
    )
    plot_winner_schedule(
        ell_grid=ell_grid,
        winner_indices=winner_results["winner_idx"],
        names=ASSET_NAMES,
        breakpoints=winner_results["breakpoints"],
        save_path=str(RESULTS_DIR / "exp3_winner_schedule.png"),
    )
    plot_pairwise_comparison(df_compare, str(RESULTS_DIR / "exp3_tractability.png"))
    if winner_results["main_breakpoint"] is not None:
        plot_scores_at_breakpoint(
            winner_results["main_breakpoint"],
            str(RESULTS_DIR / "exp3_breakpoint_zoom.png"),
        )

    # Winner schedule summary
    print("\n--- Winner Schedule Summary ---")
    unique_winners = pd.Series(winner_results["winner_names"]).value_counts()
    print("  Win frequency by asset (grid points):")
    print(unique_winners.to_string())

    # Validate paper prediction
    paper_bp = 0.366464
    computed_bp = winner_results["main_breakpoint"]
    print(f"\n  Paper expected breakpoint: {paper_bp}")
    print(f"  Computed main breakpoint:  {computed_bp}")
    if computed_bp:
        print(f"  Deviation: {abs(computed_bp - paper_bp):.6f}")

    print(f"\n  Paper expects: Treasury wins for small ℓ, Silver for large ℓ")
    print(f"  Computed winner at ℓ=0.1: {winner_results['winner_small_ell']}")
    print(f"  Computed winner at ℓ=0.8: {winner_results['winner_large_ell']}")

    print("\n" + "=" * 70)
    print("Experiment 3 Complete. Files saved to results/")
    print("=" * 70)

    return {
        "scores": scores_df,
        "crossings": df_crossings,
        "winner_results": winner_results,
        "matrices": matrix_results,
        "tractability": df_compare,
    }


if __name__ == "__main__":
    main(use_paper_params=True)
