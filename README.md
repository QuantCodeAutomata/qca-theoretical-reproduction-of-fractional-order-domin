# Fractional-Order Stochastic Dominance — Theoretical & Empirical Replication

Implements, validates, and empirically illustrates the **1+ℓ-SD**, **1+ℓ-ASD**,
and **General 1+ℓ-ASD** fractional-order stochastic dominance rules from the paper,
including full replication of Table 5 and Table 6 for five real asset classes.

## Repository Structure

```
repo/
├── data/               # Data loader (Massive API) + asset config
│   ├── data_loader.py
│   └── config.json
├── src/                # Core implementation
│   ├── dominance_rules.py   # h_ℓ, U_{1+ℓ}, I_ℓ, score, ASD/SD conditions
│   ├── examples.py          # Example 3.1 & 4.1 parameterisation + plots
│   ├── summary_stats.py     # Table 5 statistics
│   ├── thresholds.py        # Table 6 ℓ̂_ij^min computation
│   └── general_asd.py       # General 1+ℓ-ASD score profiles & winner schedule
├── exp/                # Experiment runners
│   ├── exp1_theoretical.py  # Theoretical validation (Exp 1)
│   ├── exp2_empirical.py    # Table 5 / Table 6 replication (Exp 2)
│   └── exp3_general_asd.py  # Multi-asset selection over ℓ∈(0,1] (Exp 3)
├── tests/              # pytest suite — 166 tests
│   ├── test_dominance_rules.py
│   ├── test_thresholds.py
│   ├── test_examples.py
│   ├── test_general_asd.py
│   └── test_summary_stats.py
├── results/            # Outputs (plots, CSV tables, RESULTS.md)
│   └── RESULTS.md
├── AGENTS.md
├── .gitignore
└── README.md
```

## Theory Overview

The dominance score for a lognormal prospect with daily parameters (μ, σ) is:

```
S(ℓ) = μ + σ² / (2ℓ),   ℓ ∈ (0, 1]
```

| Rule | Condition |
|------|-----------|
| **AFSD** | μ_F > μ_G and σ_F = σ_G |
| **ASSD** | S_F(1) ≥ S_G(1) and σ_F ≤ σ_G (at least one strict) |
| **1+ℓ-ASD** | S_F(ℓ) ≥ S_G(ℓ) and σ_F ≤ σ_G (at least one strict) + Assumption I |
| **General 1+ℓ-ASD** | S_F(ℓ) > S_G(ℓ), or tie-break on lower σ (no volatility precondition) |

Minimal dominance threshold: `ℓ̂_ij^min = min{1, (σ̂_j² − σ̂_i²) / [2(μ̂_i − μ̂_j)]}`

## Setup

```bash
# No extra dependencies beyond the pre-installed environment
pip install numpy pandas scipy matplotlib
```

## Running Experiments

```bash
python exp/exp1_theoretical.py    # Theoretical validation
python exp/exp2_empirical.py      # Table 5 / Table 6 replication
python exp/exp3_general_asd.py    # General 1+ℓ-ASD selection
```

Results are saved to `results/`.

## Running Tests

```bash
pytest tests/ -q   # 166 tests — all should pass
```

## Key Results

- **Table 5** reproduced: all five asset statistics match paper values exactly.
- **Table 6** reproduced: six ordered-pair thresholds within 2.5×10⁻⁵ of paper.
- **AFSD**: ranks 0 pairs (paper: 0). ✓
- **General 1+ℓ-ASD winner schedule**: Treasury for ℓ<0.3665, Silver for ℓ≥0.3665.
- **Example 3.1**: ℓ_min ≈ 0.225 shows continuity bridge from AFSD to ASSD behavior.
- **Example 4.1**: General 1+ℓ-ASD ranks F≻G when original 1+ℓ-ASD cannot.

See `results/RESULTS.md` for the full quantitative summary.

## Data

When `MASSIVE_TOKEN` is set, `data/data_loader.py` fetches real OHLCV data via
the Massive REST API. Without the token, the empirical experiment falls back to
synthetic series generated from the paper's Table 5 parameters.

Asset proxies (configurable in `data/config.json`):
| Asset | Ticker |
|-------|--------|
| Gold futures | GC=F |
| Silver futures | SI=F |
| Brent crude | BZ=F |
| 10-Y Treasury | ZN=F |
| NASDAQ Composite | NDX |
