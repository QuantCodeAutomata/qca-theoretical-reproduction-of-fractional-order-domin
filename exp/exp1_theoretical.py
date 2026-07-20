"""
exp1_theoretical.py
===================
Experiment 1: Theoretical reproduction of fractional-order dominance rules.

Reproduces:
  - Utility class U_{1+ℓ} and U_{1+ℓ}* membership verification
  - Arrow-Pratt RRA lower-bound
  - Distributional characterisation of 1+ℓ-SD via numerical integration
  - Finite-horizon lognormal equivalence
  - Limiting-case analysis (ℓ→0 and ℓ=1)
  - Example 3.1: Continuity of 1+ℓ-ASD over 1+c-ASD
  - Example 4.1: General 1+ℓ-ASD ranking power

Outputs saved to results/.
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
from scipy import stats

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
    EPS, ELL_MIN,
)
from src.examples import (
    example_3_1_setup, example_3_1_analysis, plot_example_3_1,
    example_4_1_setup, example_4_1_analysis, plot_example_4_1,
    limiting_case_analysis, plot_limiting_cases,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Candidate utility functions for class membership tests
# ---------------------------------------------------------------------------

def power_utility(alpha: float):
    """U(x) = x^α / α for α ∈ (0,1]. U'(x) = x^(α-1). U''(x) = (α-1)x^(α-2)."""
    def u_prime(x):
        return x ** (alpha - 1)
    def u_double_prime(x):
        return (alpha - 1) * x ** (alpha - 2)
    return u_prime, u_double_prime


def log_utility():
    """U(x) = log(x). U'(x) = 1/x. U''(x) = -1/x²."""
    def u_prime(x):
        return 1.0 / x
    def u_double_prime(x):
        return -1.0 / x ** 2
    return u_prime, u_double_prime


# ---------------------------------------------------------------------------
# Section 1: Utility class membership
# ---------------------------------------------------------------------------

def run_utility_class_tests() -> pd.DataFrame:
    """Verify candidate utility functions belong to U_{1+ℓ} and/or U_{1+ℓ}*."""
    print("\n=== Section 1: Utility Class Membership ===")
    x_grid = np.linspace(0.01, 10.0, 2000)
    ell_values = [0.25, 0.5, 0.75, 1.0]

    records = []
    for ell in ell_values:
        # Power utility U(x)=x^ell / ell → U'(x)=x^(ell-1)
        # φ(x) = U'(x)/x^(1/ell - 1) = x^(ell-1) / x^(1/ell-1) = x^(ell - 1/ell)
        # dφ/dx = (ell - 1/ell) x^(ell - 1/ell - 1)
        # Non-increasing iff ell - 1/ell ≤ 0 iff ell ≤ 1 ✓ (holds for ell ∈ (0,1])
        up, upp = power_utility(ell)
        in_u1ell = check_utility_class_u1ell(up, ell, x_grid)
        in_u1ell_star = check_utility_class_u1ell_star(up, ell, x_grid)
        rra_ok = check_rra_lower_bound(up, upp, ell, x_grid)

        # Log utility: U'(x)=1/x, φ(x)=x^(-(1/ell)) decreasing → U ∈ U_{1+ℓ}
        up_log, upp_log = log_utility()
        in_u1ell_log = check_utility_class_u1ell(up_log, ell, x_grid)
        in_u1ell_star_log = check_utility_class_u1ell_star(up_log, ell, x_grid)

        records.append({
            "ell": ell,
            "Power U in U_{1+ell}": in_u1ell,
            "Power U in U_{1+ell}*": in_u1ell_star,
            "Power U RRA ok": rra_ok,
            "Log U in U_{1+ell}": in_u1ell_log,
            "Log U in U_{1+ell}*": in_u1ell_star_log,
        })
        print(f"  ℓ={ell:.2f}: Power∈U_{{1+ℓ}}={in_u1ell}, Power∈U_{{1+ℓ}}*={in_u1ell_star},"
              f" Log∈U_{{1+ℓ}}={in_u1ell_log}, Log∈U_{{1+ℓ}}*={in_u1ell_star_log}")

    df = pd.DataFrame(records)
    return df


# ---------------------------------------------------------------------------
# Section 2: Distributional characterisation via numerical integration
# ---------------------------------------------------------------------------

def run_distributional_check() -> pd.DataFrame:
    """Verify 1+ℓ-SD via I_ℓ(x) = ∫_0^x (G-F) dh_ℓ ≥ 0 for test prospects."""
    print("\n=== Section 2: Distributional Characterisation (Numerical) ===")
    T = 1
    test_cases = [
        # (name, mu_F, sigma_F, mu_G, sigma_G, ell, expect_dominance)
        ("F dom G, ell=0.5", 0.001, 0.010, 0.0005, 0.015, 0.5, True),
        ("F dom G, ell=1.0", 0.001, 0.010, 0.0005, 0.015, 1.0, True),
        ("No dom (sigma_F>sigma_G)", 0.001, 0.020, 0.0005, 0.010, 0.5, False),
        ("No dom (score_F<score_G)", 0.0001, 0.010, 0.001, 0.012, 0.5, False),
    ]

    x_grid = np.linspace(0.1, 5.0, 100)
    records = []
    for name, mu_f, sigma_f, mu_g, sigma_g, ell, expected in test_cases:
        cdf_f = lognormal_wealth_cdf(T, mu_f, sigma_f)
        cdf_g = lognormal_wealth_cdf(T, mu_g, sigma_g)
        I_vals, dom = integrated_order_check(cdf_f, cdf_g, ell, x_grid)
        analytic = asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell)
        records.append({
            "case": name,
            "ell": ell,
            "I_min": float(np.min(I_vals)),
            "I_max": float(np.max(I_vals)),
            "numerical_dominates": dom,
            "analytic_dominates": analytic,
            "expected": expected,
            "consistent": dom == expected,
        })
        print(f"  {name}: I_min={np.min(I_vals):.6f}, dominates={dom} (expected={expected})")

    df = pd.DataFrame(records)
    return df


# ---------------------------------------------------------------------------
# Section 3: Finite-horizon lognormal equivalence
# ---------------------------------------------------------------------------

def run_lognormal_tests() -> pd.DataFrame:
    """Verify the finite-horizon lognormal 1+ℓ-SD condition."""
    print("\n=== Section 3: Finite-Horizon Lognormal Equivalence ===")
    test_params = [
        # (mu_F, sigma_F, mu_G, sigma_G, ell, expect_dom)
        (0.001, 0.010, 0.0005, 0.015, 0.5,  True),
        (0.001, 0.010, 0.0005, 0.015, 1.0,  True),
        # ℓ_min = (0.015²-0.010²)/(2×(0.001-0.0005)) = 0.125 → no dom at ℓ=0.1
        (0.001, 0.010, 0.0005, 0.015, 0.1,  False),
        (0.0003, 0.010, 0.0005, 0.015, 0.5, False),   # score_F < score_G at ell=0.5
        (0.001, 0.020, 0.0005, 0.015, 0.5,  False),   # sigma_F > sigma_G
    ]
    records = []
    for mu_f, sigma_f, mu_g, sigma_g, ell, expected in test_params:
        dom = asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell)
        s_f = score(mu_f, sigma_f, ell)
        s_g = score(mu_g, sigma_g, ell)
        records.append({
            "mu_F": mu_f, "sigma_F": sigma_f,
            "mu_G": mu_g, "sigma_G": sigma_g,
            "ell": ell,
            "S_F": s_f, "S_G": s_g,
            "sigma_ok": sigma_f <= sigma_g,
            "dominates": dom,
            "expected": expected,
            "correct": dom == expected,
        })
        print(f"  ell={ell}, S_F={s_f:.6f}, S_G={s_g:.6f}, "
              f"dom={dom} (expected={expected}), correct={dom==expected}")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Section 4: Asymptotic (1+ℓ-ASD) and Assumption I
# ---------------------------------------------------------------------------

def run_assumption_i_check() -> pd.DataFrame:
    """Check Assumption I: μ + σ²/(2ℓ) > 0 for various parameters."""
    print("\n=== Section 4: Assumption I Verification ===")
    test_params = [
        (0.001, 0.015, 0.5),
        (-0.005, 0.001, 0.5),   # Very negative μ, small σ → might fail
        (0.0001, 0.001, 1e-4),  # Small ell → σ²/(2ell) dominates → passes
        (-0.01, 0.02, 0.5),     # Score = -0.01 + 0.02²/1 = -0.01+0.0004 → negative
    ]
    records = []
    for mu, sigma, ell in test_params:
        s = score(mu, sigma, ell)
        ok = check_assumption_i(mu, sigma, ell)
        records.append({"mu": mu, "sigma": sigma, "ell": ell,
                         "score": s, "Assumption_I": ok})
        print(f"  μ={mu}, σ={sigma}, ℓ={ell}: score={s:.6f}, Assumption I = {ok}")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Section 5: Limiting cases (ℓ→0 and ℓ=1)
# ---------------------------------------------------------------------------

def run_limiting_cases(save_path: str) -> Dict:
    """Evaluate score behaviour at ℓ→0 and ℓ=1."""
    print("\n=== Section 5: Limiting Case Analysis ===")
    assets_test = [
        {"name": "High-σ", "mu": 0.0003, "sigma": 0.025},
        {"name": "Low-σ",  "mu": 0.0008, "sigma": 0.010},
    ]
    results = {}
    for asset in assets_test:
        res = limiting_case_analysis(asset["mu"], asset["sigma"])
        results[asset["name"]] = res
        print(f"  {asset['name']}: score@ell=1 = {res['score_at_1']:.6f}, "
              f"score@ell=1e-6 = {res['score_near_0']:.4f}")

    plot_limiting_cases(assets_test, save_path=save_path)
    return results


# ---------------------------------------------------------------------------
# Section 6: Example 3.1
# ---------------------------------------------------------------------------

def run_example_3_1(save_path: str) -> Dict:
    """Reproduce Example 3.1: continuity improvement of 1+ℓ-ASD over 1+c-ASD."""
    print("\n=== Section 6: Example 3.1 — Continuity Improvement ===")
    params = example_3_1_setup()
    result = example_3_1_analysis(params, n_ell=10_000)
    plot_example_3_1(result, save_path=save_path)

    # Summary
    ell_min = result["ell_min_analytic"]
    c_dom = result["asd_1c_dominates"]
    n_dom = int(np.sum(result["dominates_asd"]))
    n_total = len(result["ell_grid"])
    print(f"  1+c-ASD dominates: {c_dom}")
    print(f"  1+ℓ-ASD dominates for {n_dom}/{n_total} grid points "
          f"({100*n_dom/n_total:.1f}%)")
    print(f"  Analytic threshold ℓ_min: {ell_min}")
    print(f"  Score F at ℓ=1: {result['score_f_at_1']:.6f}")
    print(f"  Score G at ℓ=1: {result['score_g_at_1']:.6f}")
    return result


# ---------------------------------------------------------------------------
# Section 7: Example 4.1
# ---------------------------------------------------------------------------

def run_example_4_1(save_path: str) -> Dict:
    """Reproduce Example 4.1: general 1+ℓ-ASD ranks where 1+ℓ-ASD cannot."""
    print("\n=== Section 7: Example 4.1 — General 1+ℓ-ASD Ranking Power ===")
    params = example_4_1_setup(b=0.5, rho=0.3)
    result = example_4_1_analysis(params, n_ell=10_000)
    plot_example_4_1(result, save_path=save_path)

    print(f"  σ_F={result['sigma_F']:.6f}, σ_G={result['sigma_G']:.6f}")
    print(f"  Volatility restriction violated: {result['sigma_ordering_violated']}")
    print(f"  1+ℓ-ASD dominates for ANY ℓ: {result['asd_any']}")
    print(f"  General 1+ℓ-ASD dominates for ANY ℓ: {result['general_any']}")
    print(f"  General 1+ℓ-ASD dominates for ALL ℓ: {result['general_all']}")
    return result


# ---------------------------------------------------------------------------
# Benchmark comparison table
# ---------------------------------------------------------------------------

def run_benchmark_comparison() -> pd.DataFrame:
    """Compare AFSD, ASSD, 1+c-ASD, and 1+ℓ-ASD on a test prospect set."""
    print("\n=== Benchmark Comparison: AFSD / ASSD / 1+c / 1+ℓ-ASD ===")
    test_cases = [
        ("F1/G1", 0.001, 0.010, 0.0005, 0.015),
        ("F2/G2", 0.0006, 0.020, 0.0004, 0.025),
        ("F3/G3 equal-sigma", 0.001, 0.010, 0.0005, 0.010),
        ("F4/G4 equal-score", 0.0004, 0.015, 0.001, 0.010),
    ]
    records = []
    ell_vals = [0.25, 0.5, 0.75, 1.0]
    for name, mu_f, sigma_f, mu_g, sigma_g in test_cases:
        row = {
            "Pair": name, "mu_F": mu_f, "sigma_F": sigma_f,
            "mu_G": mu_g, "sigma_G": sigma_g,
            "AFSD": afsd_rule(mu_f, sigma_f, mu_g, sigma_g),
            "ASSD": assd_rule(mu_f, sigma_f, mu_g, sigma_g),
            "1+c-ASD": asd_1_plus_c(mu_f, sigma_f, mu_g, sigma_g),
        }
        for ell in ell_vals:
            row[f"1+ℓ-ASD(ℓ={ell})"] = asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell)
            row[f"Gen-ASD(ℓ={ell})"] = general_asd_1_plus_ell(mu_f, sigma_f, mu_g, sigma_g, ell)
        records.append(row)
        print(f"  {name}: AFSD={row['AFSD']}, ASSD={row['ASSD']}, 1+c={row['1+c-ASD']}")

    return pd.DataFrame(records).set_index("Pair")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_from_dict(d):
    """Helper to allow dict-like access on return type."""
    return d


def main() -> None:
    print("=" * 70)
    print("Experiment 1: Theoretical Fractional-Order Dominance Rules")
    print("=" * 70)

    all_results: Dict = {}

    # 1. Utility class tests
    df_utility = run_utility_class_tests()
    df_utility.to_csv(RESULTS_DIR / "exp1_utility_classes.csv")

    # 2. Distributional check
    df_dist = run_distributional_check()
    df_dist.to_csv(RESULTS_DIR / "exp1_distributional_check.csv")

    # 3. Lognormal tests
    df_lognorm = run_lognormal_tests()
    df_lognorm.to_csv(RESULTS_DIR / "exp1_lognormal_tests.csv")

    # 4. Assumption I
    df_assum = run_assumption_i_check()
    df_assum.to_csv(RESULTS_DIR / "exp1_assumption_i.csv")

    # 5. Limiting cases
    lim_results = run_limiting_cases(str(RESULTS_DIR / "limiting_cases.png"))

    # 6. Example 3.1
    ex31 = run_example_3_1(str(RESULTS_DIR / "example_3_1.png"))
    all_results["example_3_1"] = ex31

    # 7. Example 4.1
    ex41 = run_example_4_1(str(RESULTS_DIR / "example_4_1.png"))
    all_results["example_4_1"] = ex41

    # 8. Benchmark comparison
    df_bench = run_benchmark_comparison()
    df_bench.to_csv(RESULTS_DIR / "exp1_benchmark_comparison.csv")

    # Summary statistics for results
    print("\n" + "=" * 70)
    print("Experiment 1 Complete. Files saved to results/")
    print("=" * 70)

    return {
        "utility_classes": df_utility,
        "distributional": df_dist,
        "lognormal": df_lognorm,
        "assumption_i": df_assum,
        "limiting": lim_results,
        "example_3_1": ex31,
        "example_4_1": ex41,
        "benchmark": df_bench,
    }


if __name__ == "__main__":
    from typing import Dict
    main()
