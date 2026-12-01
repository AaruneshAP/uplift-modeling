# Phase 2 Summary: Response-Model Baseline

## Split (stratified on arm, 70/30, random_state=42)

| Split | Rows | Mens E-Mail | Womens E-Mail | No E-Mail |
|---|---:|---:|---:|---:|
| train | 44800 | 33.2924% | 33.4174% | 33.2902% |
| test | 19200 | 33.2917% | 33.4167% | 33.2917% |

Max arm-ratio gap between train and test: 0.0015 percentage points.

## Response model results (test set, treated-only training)

Bootstrap: 500 arm-stratified resamples of the test set, seed 42, 95% percentile intervals. Cells show `point [lo, hi]`. Uplift is any email vs No E-Mail. AUUC is the area between the Qini curve and the random line divided by n (0 = random).

| Metric | Conversion | Visit |
|---|---|---|
| AUUC (vs random, per row) | 0.00014 [-0.00041, 0.00068] | 0.00393 [0.00203, 0.00565] |
| Uplift@10% | 0.01178 [-0.00015, 0.02191] | 0.11325 [0.07585, 0.14700] |
| Uplift@20% | 0.00460 [-0.00315, 0.01255] | 0.08923 [0.06261, 0.11110] |
| Uplift@30% | 0.00507 [-0.00148, 0.01124] | 0.08788 [0.06783, 0.10543] |
| Random targeting uplift@k (= test ATE = target-all) | 0.00303 [0.00009, 0.00617] | 0.06430 [0.05365, 0.07447] |
| Target-all Qini(1) (incremental outcomes, test set) | 38.812 [1.203, 78.966] | 823.541 [687.145, 953.780] |

## Reference numbers

| Reference | Conversion | Visit |
|---|---:|---:|
| Random targeting AUUC (by construction) | 0 | 0 |
| Qini(1)/n: incremental outcomes per customer in the population | 0.00202 | 0.04289 |

Qini(1)/n equals the ATE times the treated share (N_t/n, about 2/3), so it is NOT the benchmark for uplift@k; the benchmark is the test ATE in the results table.

## Bootstrap Monte Carlo error (B = 500)

| Target | Bootstrap SD of AUUC | MC SE of mean (SD/sqrt(B)) | MC SE of 2.5% endpoint | MC SE of 97.5% endpoint |
|---|---:|---:|---:|---:|
| conversion | 0.000284 | 0.000013 | 0.000032 | 0.000030 |
| visit | 0.000925 | 0.000041 | 0.000126 | 0.000096 |

## Cross-check against scikit-uplift (test set)

| Quantity | Conversion | Visit |
|---|---:|---:|
| Distinct scores (of 19200 rows) | 1573 | 6954 |
| Max abs Qini-curve diff (at sklift x points) | 0.000e+00 | 0.000e+00 |
| AUUC diff, row-by-row curve vs sklift area | 1.972e-06 | 7.804e-07 |
| AUUC diff, tie-collapsed curve vs sklift area | 5.421e-20 | 8.674e-19 |
| Tie-collapsed normalized AUUC vs sklift qini_auc_score | 6.939e-18 | 6.939e-18 |

The row-by-row AUUC used for the headline numbers differs from scikit-uplift only because scores tie: scikit-uplift evaluates the curve at distinct score thresholds and draws one chord across each tied block, while the row-by-row curve is linear inside the block. With the tie-collapsed convention the two agree to the tolerance above.

## Findings (from the numbers above)

- **conversion, average effect**: test ATE (= target-all = random-targeting uplift@k) is 0.00303, 95% CI [0.00009, 0.00617]. The CI excludes 0, so the email has a significant average effect on conversion in the test set. The lower bound is close to 0, so this effect is borderline.
- **conversion, ranking quality**: The response model's conversion AUUC is not distinguishable from random targeting: the point estimate is 0.00014 and the 95% CI [-0.00041, 0.00068] includes 0. The result is weak.
  - uplift@10 = 0.01178 [-0.00015, 0.02191] vs test ATE 0.00303: difference +0.00875, paired bootstrap 95% CI [-0.00304, 0.01734] includes 0.
  - uplift@20 = 0.00460 [-0.00315, 0.01255] vs test ATE 0.00303: difference +0.00157, paired bootstrap 95% CI [-0.00469, 0.00851] includes 0.
  - uplift@30 = 0.00507 [-0.00148, 0.01124] vs test ATE 0.00303: difference +0.00204, paired bootstrap 95% CI [-0.00332, 0.00685] includes 0.
- **visit, average effect**: test ATE (= target-all = random-targeting uplift@k) is 0.06430, 95% CI [0.05365, 0.07447]. The CI excludes 0, so the email has a significant average effect on visit in the test set.
- **visit, ranking quality**: The response model's AUUC beats random targeting: 0.00393, 95% CI [0.00203, 0.00565] excludes 0.
  - uplift@10 = 0.11325 [0.07585, 0.14700] vs test ATE 0.06430: difference +0.04895, paired bootstrap 95% CI [0.01235, 0.08191] excludes 0.
  - uplift@20 = 0.08923 [0.06261, 0.11110] vs test ATE 0.06430: difference +0.02494, paired bootstrap 95% CI [0.00076, 0.04460] excludes 0.
  - uplift@30 = 0.08788 [0.06783, 0.10543] vs test ATE 0.06430: difference +0.02358, paired bootstrap 95% CI [0.00765, 0.03832] excludes 0.

![Qini curves](qini_curves.png)
