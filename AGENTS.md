# Repository: Fractional-Order Stochastic Dominance Rules

## Purpose
Implements and validates theoretical fractional-order stochastic dominance rules
(1+ℓ-SD, 1+ℓ-ASD, General 1+ℓ-ASD) from the paper on fractional-order dominance,
along with empirical replication of Table 5 and Table 6 for five asset classes.

## Key Mathematical Objects

### Score Function
S_i(ℓ) = μ_i + σ_i² / (2ℓ)   for ℓ ∈ (0,1]

### Dominance Rules
- **AFSD**: μ_F > μ_G AND σ_F = σ_G
- **ASSD**: μ_F + σ_F²/2 ≥ μ_G + σ_G²/2 AND σ_F ≤ σ_G (at least one strict)
- **1+c-ASD**: S_F(1) > S_G(1) AND σ_F ≤ σ_G (μ+σ²/2 is the ASSD score at ℓ=1)
- **1+ℓ-SD**: μ_F + σ_F²/(2ℓ) ≥ μ_G + σ_G²/(2ℓ) AND σ_F ≤ σ_G (at least one strict)
- **1+ℓ-ASD**: Same as 1+ℓ-SD plus Assumption I: μ + σ²/(2ℓ) > 0
- **General 1+ℓ-ASD**: S_i(ℓ) > S_j(ℓ), or tie-break on lower σ

### Threshold for 1+ℓ-ASD
ℓ̂_ij^min = min{1, (σ̂_j² - σ̂_i²) / [2(μ̂_i - μ̂_j)]}
(valid only when σ̂_i < σ̂_j AND μ̂_i > μ̂_j)

## Structure
- `src/dominance_rules.py`: Core dominance logic (Exp 1)
- `src/examples.py`: Example 3.1 and 4.1 reproductions (Exp 1)
- `src/summary_stats.py`: Table 5 statistics (Exp 2)
- `src/thresholds.py`: Table 6 threshold computation (Exp 2)
- `src/general_asd.py`: General 1+ℓ-ASD multi-asset selection (Exp 3)
- `data/data_loader.py`: Massive API data retrieval
- `data/config.json`: Asset proxy configuration
- `exp/exp1_theoretical.py`: Exp 1 runner
- `exp/exp2_empirical.py`: Exp 2 runner
- `exp/exp3_general_asd.py`: Exp 3 runner
- `tests/`: pytest suite

## Data Sources
- Massive API (MASSIVE_TOKEN env var)
- Five assets: Gold futures (GC=F), Silver futures (SI=F), Brent crude (BZ=F),
  10-Y Treasury (ZN=F), NASDAQ Composite (NDX or QQQ proxy)

## Important Notes
- All log-returns: r_t = log(R_t / R_{t-1})
- Sample std dev uses denominator n-1
- No cross-asset date alignment in baseline
- Double precision (float64) throughout
- Equality tolerance: 1e-12
- ℓ grid: np.linspace(1e-6, 1, 10000)
- Exp 1 Section 3 — at ℓ=0.1, analytic ℓ_min=(0.015²−0.010²)/(2×0.0005)=0.125;
  dominance is False at ℓ=0.1<0.125 and True for ℓ≥0.125

## Test Suite Fixes
- `test_thresholds.py`: must `import pandas as pd` for `pd.notna()` (not `math.isnan`)
- `test_thresholds.py`: numpy bool comparison needs `bool(val) is True`, not `val is True`
- `exp1_theoretical.py` Section 3: expected dominance at ℓ=0.1 is False (ℓ_min=0.125)

## Key Empirical Results (166 tests passing)
- Table 5 statistics match paper exactly
- Table 6 thresholds within 2.5×10⁻⁵ of paper values
- AFSD: 0 pairs among 5 assets (paper: 0) ✓
- General 1+ℓ-ASD breakpoint: 0.366488 (paper: 0.366464) ✓
- Winner: Treasury for ℓ<0.366488, Silver for ℓ≥0.366488
- All results in results/RESULTS.md
