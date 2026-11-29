# LS-DFFE explanation case study: superconductivity, seed 0

Regime A test split: 1600 queries, case base of 6400 training rows (K = 12, M = 15). Case ids are row indices of the curated dataset (`benchmark_utils.load_rows` / `case_info`; formulas and merged-record counts in parentheses). Test RMSE = 11.86 K.

Of the 6400 stored cases, 1034 merge several original records with identical inputs (up to 83); their target is the mean of those records.

## Exact matches

0 of 1600 test queries encode to exactly the same latent vector as a stored case.

## Rule concentration over the 1600 rule-based test queries

| Statistic | Value |
| :--- | ---: |
| Active rules per query | 15.0 |
| Weight share of the strongest rule | 11.1% |
| Weight share of the top 3 rules | 29.3% |
| Weight share of the top 5 rules | 44.4% |
| Rules needed for 80% of the weight (median / mean) | 11 / 11.3 |
| Distinct anchor cases per explanation | 7.9 |
| Weight share of the strongest anchor case (all its rules) | 31.4% |
| Weight share of the top 3 anchor cases | 63.9% |
| Distinct cases (anchors + directions) per explanation | 9.6 |
| Rules in interpolation mode (0 ≤ t ≤ 1) | 72.2% |

## Reliability vs. actual error

All test queries. Spearman correlation between ρ and |error|: -0.332 (rule-based queries only: -0.332). Among rule-based queries, mean |error| in the 20% most reliable: 3.56 K; in the 20% least reliable: 11.92 K (3.3×).

## High-reliability query (top 10% of ρ, median error within it)

**Query #12767 (Ba1Fe1.906Co0.094As2, 7 records)** | true critical_temp = 17.46 K | predicted = **15.92 K** (error -1.54 K) | reliability ρ = **0.830** (support S = 0.874, consensus C = 0.949)

| Rule | Anchor case *i* (critical_temp) | Direction case *j* (critical_temp) | ‖z\*−z_i‖ | μ_close | μ_par | t | Mode | Rule output ỹ_ij | Share |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | #13083 (17.1 K) | #12867 (22.9 K) | 0.009 | 0.910 | 0.996 | -0.03 | extrapolation | 16.9 K | 6.9% |
| 2 | #13083 (17.1 K) | #13057 (23.5 K) | 0.009 | 0.910 | 0.996 | -0.04 | extrapolation | 16.8 K | 6.9% |
| 3 | #13083 (17.1 K) | #13785 (22.4 K) | 0.009 | 0.910 | 0.996 | -0.05 | extrapolation | 16.8 K | 6.9% |
| 4 | #13083 (17.1 K) | #13279 (23.5 K) | 0.009 | 0.910 | 0.995 | -0.07 | extrapolation | 16.7 K | 6.9% |
| 5 | #13083 (17.1 K) | #12716 (24.0 K) | 0.009 | 0.910 | 0.995 | -0.08 | extrapolation | 16.5 K | 6.9% |
| 6–15 | | | | | | | | 15.5 K (avg.) | 65.4% |

Share-weighted sum of all 15 rule outputs = 15.92 K (= the prediction; difference 9.5e-07 K).

Grouped by anchor case (2 cases):

| Anchor case | critical_temp | μ_close | Rules | Share | Mean rule output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| #13083 (Ba1Fe1.904Co0.096As2) | 17.1 K | 0.910 | 9 | 62.2% | 16.6 K |
| #13783 (Ba1Fe1.902Co0.098As2) | 15.8 K | 0.829 | 6 | 37.8% | 14.9 K |

Rule 1: query #12767 (Ba1Fe1.906Co0.094As2, 7 records), anchor #13083 (Ba1Fe1.904Co0.096As2), direction #12867 (Ba1Fe1.84Co0.16As2, 4 records).

Rule 1 cases in input space: the 6 features where the query differs most from anchor #13083 (difference in training-set standard deviations):

| Feature | Query #12767 | Anchor #13083 | Direction #12867 | Query − anchor (sd) |
| :--- | ---: | ---: | ---: | ---: |
| `wtd_entropy_ThermalConductivity` | 0.9917 | 0.9936 | 1.048 | -0.01 |
| `wtd_entropy_ElectronAffinity` | 0.799 | 0.8005 | 0.8423 | -0.01 |
| `wtd_entropy_Density` | 1.064 | 1.065 | 1.112 | -0.01 |
| `wtd_entropy_fie` | 1.056 | 1.057 | 1.09 | -0.00 |
| `wtd_range_atomic_radius` | 56.61 | 56.49 | 52.54 | +0.00 |
| `wtd_entropy_Valence` | 1.016 | 1.017 | 1.051 | -0.00 |

Median |query − anchor| over all 81 features: 0.00 sd.

## Low-reliability query (bottom 10% of ρ, median error within it)

**Query #6070 (Eu1.5Ce0.5Sr2Cu1Ti1O10)** | true critical_temp = 22.00 K | predicted = **30.19 K** (error 8.19 K) | reliability ρ = **0.016** (support S = 0.030, consensus C = 0.535)

| Rule | Anchor case *i* (critical_temp) | Direction case *j* (critical_temp) | ‖z\*−z_i‖ | μ_close | μ_par | t | Mode | Rule output ỹ_ij | Share |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | #7366 (20.0 K) | #6788 (27.2 K) | 6.734 | 0.140 | 0.369 | 0.59 | interpolation | 24.3 K | 11.4% |
| 2 | #6788 (27.2 K) | #7366 (20.0 K) | 5.499 | 0.200 | 0.201 | 0.41 | interpolation | 24.3 K | 8.9% |
| 3 | #7366 (20.0 K) | #6786 (40.0 K) | 6.734 | 0.140 | 0.283 | 0.54 | interpolation | 30.9 K | 8.8% |
| 4 | #6786 (40.0 K) | #7366 (20.0 K) | 6.141 | 0.166 | 0.208 | 0.46 | interpolation | 30.9 K | 7.6% |
| 5 | #7387 (56.0 K) | #7366 (20.0 K) | 6.974 | 0.130 | 0.244 | 0.52 | interpolation | 37.4 K | 7.0% |
| 6–15 | | | | | | | | 31.2 K (avg.) | 56.2% |

Share-weighted sum of all 15 rule outputs = 30.19 K (= the prediction; difference 0.0e+00 K).

Grouped by anchor case (9 cases):

| Anchor case | critical_temp | μ_close | Rules | Share | Mean rule output |
| :--- | :---: | :---: | :---: | :---: | :---: |
| #7366 (La1Ba1Ca1Cu2.5P0.5O9) | 20.0 K | 0.140 | 4 | 31.9% | 26.7 K |
| #6788 (Pb0.5Cd0.5Sr1.8Eu1.6Ce0.6Cu2O9, 2 records) | 27.2 K | 0.200 | 2 | 14.8% | 21.3 K |
| #6786 (Tl0.5Pb0.5Sr2Eu1.8Ce0.2Cu2O9) | 40.0 K | 0.166 | 2 | 12.4% | 27.0 K |
| #13606 (Tl0.5Pb0.5Sr1.8Yb0.2Ca0.4Mg0.6Cu2O7) | 102.7 K | 0.138 | 2 | 12.1% | 48.0 K |
| #7387 (Re0.25Sr2Ce2.01Y0.99Cu2.75O11) | 56.0 K | 0.130 | 1 | 7.0% | 37.4 K |
| #6957 (Ru0.95Co0.05Sr2Gd1CuO8) | 5.5 K | 0.188 | 1 | 6.7% | 16.9 K |
| #5634 (Tl0.5Pb0.5Sr2Ca0.8Y0.2Cu2O7) | 105.2 K | 0.130 | 1 | 5.2% | 37.7 K |
| #4889 (Tl0.5Pb0.5Sr1.84Nd0.16Ca1Cu2O7) | 102.0 K | 0.135 | 1 | 5.0% | 37.9 K |
| #6534 (Bi1.7Pb0.3Sr2Ca0.65Y0.35Cu1.94Zn0.06O8) | 62.1 K | 0.135 | 1 | 4.8% | 36.2 K |

Rule 1: query #6070 (Eu1.5Ce0.5Sr2Cu1Ti1O10), anchor #7366 (La1Ba1Ca1Cu2.5P0.5O9), direction #6788 (Pb0.5Cd0.5Sr1.8Eu1.6Ce0.6Cu2O9, 2 records).

Rule 1 cases in input space: the 6 features where the query differs most from anchor #7366 (difference in training-set standard deviations):

| Feature | Query #6070 | Anchor #7366 | Direction #6788 | Query − anchor (sd) |
| :--- | ---: | ---: | ---: | ---: |
| `wtd_entropy_Density` | 1.551 | 1.059 | 1.62 | +1.53 |
| `wtd_mean_ThermalConductivity` | 32.42 | 82.09 | 59.86 | -1.05 |
| `wtd_range_ThermalConductivity` | 24.98 | 66.66 | 49.99 | -0.93 |
| `wtd_entropy_FusionHeat` | 1.59 | 1.264 | 1.553 | +0.88 |
| `wtd_std_ThermalConductivity` | 95.68 | 150.4 | 130 | -0.86 |
| `range_Valence` | 2 | 3 | 2 | -0.82 |

Median |query − anchor| over all 81 features: 0.16 sd.
