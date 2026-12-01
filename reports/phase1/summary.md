# Phase 1 Randomization & Baseline Diagnostics

## Dataset & Run Metadata

- **Dataset**: `hillstrom` (64,000 rows)
- **Data source**: scikit-uplift (fetch_hillstrom)
- **Random seed**: `42`
- **Significance level (alpha)**: `0.05`
- **SMD threshold**: `±0.1`
- **Overall visit rate**: `0.146781`
- **Overall conversion rate**: `0.009031`

## 1. Sample Ratio Mismatch (Chi-Square Goodness-of-Fit vs Equal Thirds)

| Arm | Observed Count | Expected Count | Difference |
| --- | ---: | ---: | ---: |
| Mens E-Mail | 21,307 | 21,333.33 | -26.33 |
| Womens E-Mail | 21,387 | 21,333.33 | +53.67 |
| No E-Mail | 21,306 | 21,333.33 | -27.33 |

- **Chi-square statistic**: `0.2025` | **p-value**: `0.9037` | **Result (`p >= 0.05`)**: **PASS**

## 2. Covariate Balance (Any E-Mail vs No E-Mail)

| Feature | Mean (Any E-Mail) | Mean (No E-Mail) | SMD | |SMD| | Flagged (|SMD| > 0.1) | Welch t-test p-value |
| --- | ---: | ---: | ---: | ---: | :---: | ---: |
| `recency` | 5.7707 | 5.7497 | +0.0060 | 0.0060 | No | 0.4738 |
| `history` | 242.6860 | 240.8827 | +0.0071 | 0.0071 | No | 0.3982 |
| `mens` | 0.5499 | 0.5532 | -0.0066 | 0.0066 | No | 0.4306 |
| `womens` | 0.5508 | 0.5476 | +0.0063 | 0.0063 | No | 0.4552 |
| `newbie` | 0.5024 | 0.5020 | +0.0008 | 0.0008 | No | 0.9206 |
| `channel_Multichannel` | 0.1208 | 0.1223 | -0.0047 | 0.0047 | No | — |
| `channel_Phone` | 0.4379 | 0.4378 | +0.0002 | 0.0002 | No | — |
| `channel_Web` | 0.4414 | 0.4399 | +0.0029 | 0.0029 | No | — |
| `zip_code_Rural` | 0.1505 | 0.1473 | +0.0088 | 0.0088 | No | — |
| `zip_code_Surburban` | 0.4486 | 0.4518 | -0.0064 | 0.0064 | No | — |
| `zip_code_Urban` | 0.4010 | 0.4009 | +0.0001 | 0.0001 | No | — |

### 2b. Per-Arm Pairwise Covariate Balance (Mens vs Womens vs No E-Mail)

| Comparison | Feature | Mean (Arm A) | Mean (Arm B) | SMD | |SMD| | Flagged (|SMD| > 0.1) | Welch t-test p-value |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: |
| Mens E-Mail vs No E-Mail | `recency` | 5.7736 | 5.7497 | +0.0068 | 0.0068 | No | 0.4807 |
| Mens E-Mail vs No E-Mail | `history` | 242.8359 | 240.8827 | +0.0076 | 0.0076 | No | 0.4320 |
| Mens E-Mail vs No E-Mail | `mens` | 0.5509 | 0.5532 | -0.0046 | 0.0046 | No | 0.6362 |
| Mens E-Mail vs No E-Mail | `womens` | 0.5514 | 0.5476 | +0.0076 | 0.0076 | No | 0.4335 |
| Mens E-Mail vs No E-Mail | `newbie` | 0.5015 | 0.5020 | -0.0009 | 0.0009 | No | 0.9267 |
| Mens E-Mail vs No E-Mail | `channel_Multichannel` | 0.1209 | 0.1223 | -0.0042 | 0.0042 | No | — |
| Mens E-Mail vs No E-Mail | `channel_Phone` | 0.4337 | 0.4378 | -0.0083 | 0.0083 | No | — |
| Mens E-Mail vs No E-Mail | `channel_Web` | 0.4454 | 0.4399 | +0.0110 | 0.0110 | No | — |
| Mens E-Mail vs No E-Mail | `zip_code_Rural` | 0.1522 | 0.1473 | +0.0137 | 0.0137 | No | — |
| Mens E-Mail vs No E-Mail | `zip_code_Surburban` | 0.4459 | 0.4518 | -0.0117 | 0.0117 | No | — |
| Mens E-Mail vs No E-Mail | `zip_code_Urban` | 0.4019 | 0.4009 | +0.0020 | 0.0020 | No | — |
| Womens E-Mail vs No E-Mail | `recency` | 5.7678 | 5.7497 | +0.0052 | 0.0052 | No | 0.5925 |
| Womens E-Mail vs No E-Mail | `history` | 242.5366 | 240.8827 | +0.0065 | 0.0065 | No | 0.5012 |
| Womens E-Mail vs No E-Mail | `mens` | 0.5489 | 0.5532 | -0.0086 | 0.0086 | No | 0.3726 |
| Womens E-Mail vs No E-Mail | `womens` | 0.5501 | 0.5476 | +0.0049 | 0.0049 | No | 0.6093 |
| Womens E-Mail vs No E-Mail | `newbie` | 0.5032 | 0.5020 | +0.0026 | 0.0026 | No | 0.7917 |
| Womens E-Mail vs No E-Mail | `channel_Multichannel` | 0.1206 | 0.1223 | -0.0053 | 0.0053 | No | — |
| Womens E-Mail vs No E-Mail | `channel_Phone` | 0.4420 | 0.4378 | +0.0086 | 0.0086 | No | — |
| Womens E-Mail vs No E-Mail | `channel_Web` | 0.4374 | 0.4399 | -0.0051 | 0.0051 | No | — |
| Womens E-Mail vs No E-Mail | `zip_code_Rural` | 0.1487 | 0.1473 | +0.0040 | 0.0040 | No | — |
| Womens E-Mail vs No E-Mail | `zip_code_Surburban` | 0.4512 | 0.4518 | -0.0011 | 0.0011 | No | — |
| Womens E-Mail vs No E-Mail | `zip_code_Urban` | 0.4001 | 0.4009 | -0.0018 | 0.0018 | No | — |
| Mens E-Mail vs Womens E-Mail | `recency` | 5.7736 | 5.7678 | +0.0016 | 0.0016 | No | 0.8647 |
| Mens E-Mail vs Womens E-Mail | `history` | 242.8359 | 242.5366 | +0.0012 | 0.0012 | No | 0.9046 |
| Mens E-Mail vs Womens E-Mail | `mens` | 0.5509 | 0.5489 | +0.0040 | 0.0040 | No | 0.6758 |
| Mens E-Mail vs Womens E-Mail | `womens` | 0.5514 | 0.5501 | +0.0026 | 0.0026 | No | 0.7848 |
| Mens E-Mail vs Womens E-Mail | `newbie` | 0.5015 | 0.5032 | -0.0034 | 0.0034 | No | 0.7216 |
| Mens E-Mail vs Womens E-Mail | `channel_Multichannel` | 0.1209 | 0.1206 | +0.0011 | 0.0011 | No | — |
| Mens E-Mail vs Womens E-Mail | `channel_Phone` | 0.4337 | 0.4420 | -0.0169 | 0.0169 | No | — |
| Mens E-Mail vs Womens E-Mail | `channel_Web` | 0.4454 | 0.4374 | +0.0162 | 0.0162 | No | — |
| Mens E-Mail vs Womens E-Mail | `zip_code_Rural` | 0.1522 | 0.1487 | +0.0097 | 0.0097 | No | — |
| Mens E-Mail vs Womens E-Mail | `zip_code_Surburban` | 0.4459 | 0.4512 | -0.0107 | 0.0107 | No | — |
| Mens E-Mail vs Womens E-Mail | `zip_code_Urban` | 0.4019 | 0.4001 | +0.0037 | 0.0037 | No | — |

![Covariate Balance Love Plot](smd_balance.png)

## 3. Outcome Rates per Arm (95% Wilson Intervals)

| Outcome | Arm | N | Successes | Rate | 95% Wilson CI Low | 95% Wilson CI High |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| visit | Mens E-Mail | 21,307 | 3,894 | 0.182757 | 0.177625 | 0.188003 |
| visit | Womens E-Mail | 21,387 | 3,238 | 0.151400 | 0.146659 | 0.156267 |
| visit | No E-Mail | 21,306 | 2,262 | 0.106167 | 0.102102 | 0.110375 |
| conversion | Mens E-Mail | 21,307 | 267 | 0.012531 | 0.011123 | 0.014115 |
| conversion | Womens E-Mail | 21,387 | 189 | 0.008837 | 0.007668 | 0.010183 |
| conversion | No E-Mail | 21,306 | 122 | 0.005726 | 0.004798 | 0.006832 |

![Outcome Rates by Arm](outcome_rates.png)

## 4. Naive Effect Preview vs No E-Mail (Diagnostic Preview Only — Not a Model)

> This table reports raw unadjusted differences in arm-level proportions as a sanity preview only. It is not a predictive or heterogeneous uplift model.

| Outcome | Arm vs No E-Mail | Rate (Arm) | Rate (No E-Mail) | Difference | 95% CI Low | 95% CI High |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| visit | Mens E-Mail | 0.182757 | 0.106167 | +0.076590 | +0.069954 | +0.083226 |
| visit | Womens E-Mail | 0.151400 | 0.106167 | +0.045233 | +0.038894 | +0.051572 |
| conversion | Mens E-Mail | 0.012531 | 0.005726 | +0.006805 | +0.005000 | +0.008610 |
| conversion | Womens E-Mail | 0.008837 | 0.005726 | +0.003111 | +0.001499 | +0.004723 |

## Findings

- **Randomization split (SRM)**: Across `64,000` rows (expected `21,333.33` per arm), observed arm counts are `Mens E-Mail`: `21,307`, `Womens E-Mail`: `21,387`, `No E-Mail`: `21,306`. The chi-square goodness-of-fit statistic is `0.2025` (`p = 0.9037`), so there is no statistically significant sample ratio mismatch at `alpha = 0.05`.
- **Covariate balance (Any E-Mail vs No E-Mail)**: `0` of `11` checked features exceed `|SMD| > 0.1`. The largest imbalance is `zip_code_Rural` with `|SMD| = 0.0088`. Among numeric features, the smallest Welch t-test p-value is `0.3982` (`history`).
- **Per-arm covariate balance**: Across all `33` pairwise arm-feature checks (`Mens E-Mail vs No E-Mail`, `Womens E-Mail vs No E-Mail`, `Mens E-Mail vs Womens E-Mail`), `0` exceed `|SMD| > 0.1`. The largest pairwise imbalance is `channel_Phone` in `Mens E-Mail vs Womens E-Mail` (`|SMD| = 0.0169`), and the smallest numeric Welch t-test p-value is `0.3726` (`mens` in `Womens E-Mail vs No E-Mail`).
- **Overall outcome sanity**: Overall visit rate is `0.146781` and overall conversion rate is `0.009031`.
- **Naive visit lift preview**: `Mens E-Mail` shows `+0.076590` (95% CI `[+0.069954, +0.083226]`) and `Womens E-Mail` shows `+0.045233` (95% CI `[+0.038894, +0.051572]`) relative to `No E-Mail` (`0.106167`).
- **Naive conversion lift preview**: `Mens E-Mail` shows `+0.006805` (95% CI `[+0.005000, +0.008610]`) and `Womens E-Mail` shows `+0.003111` (95% CI `[+0.001499, +0.004723]`) relative to `No E-Mail` (`0.005726`).
