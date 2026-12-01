# Phase 5b: Explainability of the uplift scores

Fixed Phase 2 split (seed 42), intent-to-treat (any email vs No E-Mail). SHAP: `shap.TreeExplainer`, `model_output="probability"`, `feature_perturbation="interventional"`, shap 0.51.0; background 500 train rows, explained sample 3000 test rows (both seed 42). The CATE is explained in probability space as SHAP(f(X,T=1)) - SHAP(f(X,T=0)), where the background's treatment column is set to 1 for the first term and 0 for the second (so the baseline difference is the mean CATE on the background, and the treatment column's own SHAP is 0). Features are the Phase 2 matrix (5 numeric + 3 zip_code + 3 channel dummies); the raw-feature rankings sum the dummies of zip_code and channel (SHAP is additive, so summing is exact).

**What SHAP means here.** SHAP describes what the model uses, not a causal effect of the features. A feature with a large mean |SHAP| is one the fitted model's CATE depends on; it does not mean changing that feature would change a customer's response to email. The raw-data comparison below is the check against the randomized experiment.

**Caveat on conversion.** No conversion learner separated from random in Phase 3 (every learner's AUUC CI includes 0), and in the Phase 5a repeated splits the conversion AUUCs stay tiny (S-learner mean 0.00013, SD 0.00013) and beat the response model in at most 4/10 splits. Conversion SHAP patterns may therefore be noise.

## Additivity check

Tolerance 1e-06. For each explained row, baseline difference + sum of per-feature SHAP differences vs the model's predicted CATE:

| Target | Learner | Baseline difference | Max abs error | Tie entries nudged | Nudges reverted | Max prediction change from nudge | Result |
|---|---|---|---|---|---|---|---|
| conversion | S-learner | +0.006691 | 1.53e-08 | 1 | 0 | 0e+00 | PASS |
| conversion | T-learner | +0.008582 | 1.57e-08 | 8 | 0 | 0e+00 | PASS |
| visit | S-learner | +0.059323 | 2.53e-08 | 1 | 0 | 0e+00 | PASS |
| visit | T-learner | +0.055551 | 2.72e-08 | 9 | 0 | 0e+00 | PASS |

**Threshold-tie nudge.** Without any adjustment, 7 of the 3,000 sampled rows failed the 1e-6 check (3 for the conversion T-learner, 4 for the visit T-learner; max error 3.4e-2); the S-learner had 0 failing rows. Every failing row had a feature value (`history`, e.g. 184.73 against a LightGBM threshold of 184.73000000000005) sitting on a split threshold. Float32 rounding was ruled out as the cause (shap's inputs and thresholds are float64, and float32 rounding did not change the failing rows' predictions). Entries within 1e-9 (relative) of a threshold are therefore moved by 1e-6 (relative) to the side LightGBM already routes them, in both the explained rows and the background. A 1e-9 step did not fix the failing rows; 1e-6 did. A nudge is kept only if `predict_proba` is identical before and after (the table shows the max change, 0, and how many nudges were reverted). What this shows: shap routes values within about 1e-6 of a split threshold differently from LightGBM's `predict_proba`; I did not trace why. The SHAP values for those few rows are for inputs 1e-6 away from the originals, which the model scores identically.

The S-learner CATE reconstructed from the SHAP-fitted model matches `learners.s_learner` on the sample (max abs diff 0.0e+00); the T-learner matches `learners.t_learner` (max abs diff 0.0e+00).

## Feature rankings (mean |SHAP| of the CATE, probability points)

### conversion

Raw features (dummies summed):

| S rank | Feature | S mean abs SHAP | T rank | T mean abs SHAP |
|---|---|---|---|---|
| 1 | history | 0.00401 | 1 | 0.00615 |
| 2 | recency | 0.00251 | 2 | 0.00406 |
| 3 | newbie | 0.00133 | 3 | 0.00192 |
| 4 | channel | 0.00126 | 6 | 0.00154 |
| 5 | womens | 0.00107 | 4 | 0.00180 |
| 6 | zip_code | 0.00095 | 5 | 0.00174 |
| 7 | mens | 0.00052 | 7 | 0.00065 |

Spearman correlation of the two rankings (7 raw features, mean |SHAP|): 0.893; on the 11 one-hot columns: 0.927.

One-hot columns (S-learner / T-learner order):

| S rank | Column | S mean abs SHAP | T rank | T mean abs SHAP |
|---|---|---|---|---|
| 1 | history | 0.00401 | 1 | 0.00615 |
| 2 | recency | 0.00251 | 2 | 0.00406 |
| 3 | newbie | 0.00133 | 3 | 0.00192 |
| 4 | womens | 0.00107 | 4 | 0.00180 |
| 5 | channel_Phone | 0.00097 | 5 | 0.00110 |
| 6 | mens | 0.00052 | 8 | 0.00065 |
| 7 | zip_code_Surburban | 0.00047 | 6 | 0.00080 |
| 8 | zip_code_Rural | 0.00044 | 9 | 0.00064 |
| 9 | channel_Web | 0.00037 | 10 | 0.00042 |
| 10 | zip_code_Urban | 0.00032 | 7 | 0.00077 |
| 11 | channel_Multichannel | 0.00017 | 11 | 0.00030 |

### visit

Raw features (dummies summed):

| S rank | Feature | S mean abs SHAP | T rank | T mean abs SHAP |
|---|---|---|---|---|
| 1 | womens | 0.02336 | 2 | 0.02239 |
| 2 | mens | 0.01311 | 4 | 0.01347 |
| 3 | history | 0.01287 | 1 | 0.02862 |
| 4 | recency | 0.00844 | 3 | 0.01749 |
| 5 | newbie | 0.00558 | 5 | 0.01113 |
| 6 | zip_code | 0.00449 | 7 | 0.00903 |
| 7 | channel | 0.00404 | 6 | 0.01045 |

Spearman correlation of the two rankings (7 raw features, mean |SHAP|): 0.786; on the 11 one-hot columns: 0.936.

One-hot columns (S-learner / T-learner order):

| S rank | Column | S mean abs SHAP | T rank | T mean abs SHAP |
|---|---|---|---|---|
| 1 | womens | 0.02336 | 2 | 0.02239 |
| 2 | mens | 0.01311 | 4 | 0.01347 |
| 3 | history | 0.01287 | 1 | 0.02862 |
| 4 | recency | 0.00844 | 3 | 0.01749 |
| 5 | newbie | 0.00558 | 5 | 0.01113 |
| 6 | zip_code_Rural | 0.00343 | 7 | 0.00583 |
| 7 | channel_Web | 0.00333 | 6 | 0.00731 |
| 8 | channel_Phone | 0.00254 | 8 | 0.00400 |
| 9 | zip_code_Surburban | 0.00143 | 10 | 0.00327 |
| 10 | zip_code_Urban | 0.00128 | 9 | 0.00355 |
| 11 | channel_Multichannel | 0.00094 | 11 | 0.00230 |

## Raw-data check of the top three features

Raw uplift = treated rate - control rate per bin with a 95% Wald CI, on train+test combined (64,000 rows). Continuous features are cut into 5 quantile bins (edges from the combined data; ties merge bins); binary flags, zip_code and channel use their categories. Model mean CATE per bin uses the 3,000-row test sample. 'Differs' compares the raw-uplift highest and lowest bins with a Wald test on the difference of their uplifts; because those extremes are picked from the same data, this is a lenient screen, not a corrected test. 'Model agrees' means the model's mean CATE is higher in the raw-highest bin than in the raw-lowest bin.

### conversion: history

| Bin | n (train+test) | Raw uplift [95% CI] | S mean CATE | T mean CATE | n in sample |
|---|---|---|---|---|---|
| (-inf, 50.298] | 12800 | +0.0046 [+0.0019, +0.0072] | +0.0064 | +0.0067 | 599 |
| (50.298, 115.28] | 12801 | +0.0046 [+0.0018, +0.0074] | +0.0053 | +0.0063 | 612 |
| (115.28, 210.81] | 12800 | +0.0043 [+0.0016, +0.0071] | +0.0048 | +0.0048 | 598 |
| (210.81, 382.032] | 12799 | +0.0031 [-0.0005, +0.0067] | +0.0040 | +0.0059 | 568 |
| (382.032, inf] | 12800 | +0.0081 [+0.0043, +0.0118] | +0.0088 | +0.0074 | 623 |

Highest raw bin `(382.032, inf]`, lowest `(210.81, 382.032]`: difference +0.0050 [-0.0002, +0.0102] (differs beyond CIs: no). Model direction agrees: S-learner yes, T-learner yes. Spearman of bin uplift vs model mean CATE: S +0.90, T +0.80.

### conversion: recency

| Bin | n (train+test) | Raw uplift [95% CI] | S mean CATE | T mean CATE | n in sample |
|---|---|---|---|---|---|
| (-inf, 2.0] | 16489 | +0.0062 [+0.0029, +0.0095] | +0.0072 | +0.0082 | 788 |
| (2.0, 4.0] | 10981 | +0.0038 [+0.0000, +0.0076] | +0.0049 | +0.0056 | 503 |
| (4.0, 7.0] | 13193 | +0.0034 [+0.0007, +0.0062] | +0.0056 | +0.0036 | 618 |
| (7.0, 10.0] | 17501 | +0.0062 [+0.0040, +0.0084] | +0.0061 | +0.0063 | 820 |
| (10.0, inf] | 5836 | +0.0035 [-0.0005, +0.0075] | +0.0039 | +0.0074 | 271 |

Highest raw bin `(-inf, 2.0]`, lowest `(4.0, 7.0]`: difference +0.0028 [-0.0015, +0.0071] (differs beyond CIs: no). Model direction agrees: S-learner yes, T-learner yes. Spearman of bin uplift vs model mean CATE: S +0.70, T +0.70.

### conversion: newbie

| Bin | n (train+test) | Raw uplift [95% CI] | S mean CATE | T mean CATE | n in sample |
|---|---|---|---|---|---|
| 0 | 31856 | +0.0036 [+0.0014, +0.0058] | +0.0052 | +0.0068 | 1427 |
| 1 | 32144 | +0.0063 [+0.0046, +0.0081] | +0.0065 | +0.0057 | 1573 |

Highest raw bin `1`, lowest `0`: difference +0.0028 [-0.0001, +0.0056] (differs beyond CIs: no). Model direction agrees: S-learner yes, T-learner NO. Spearman of bin uplift vs model mean CATE: S +1.00, T -1.00.

### visit: womens

| Bin | n (train+test) | Raw uplift [95% CI] | S mean CATE | T mean CATE | n in sample |
|---|---|---|---|---|---|
| 0 | 28818 | +0.0400 [+0.0323, +0.0478] | +0.0430 | +0.0473 | 1355 |
| 1 | 35182 | +0.0778 [+0.0702, +0.0854] | +0.0710 | +0.0718 | 1645 |

Highest raw bin `1`, lowest `0`: difference +0.0378 [+0.0270, +0.0487] (differs beyond CIs: yes). Model direction agrees: S-learner yes, T-learner yes. Spearman of bin uplift vs model mean CATE: S +1.00, T +1.00.

### visit: mens

| Bin | n (train+test) | Raw uplift [95% CI] | S mean CATE | T mean CATE | n in sample |
|---|---|---|---|---|---|
| 0 | 28734 | +0.0723 [+0.0644, +0.0802] | +0.0645 | +0.0664 | 1335 |
| 1 | 35266 | +0.0517 [+0.0442, +0.0591] | +0.0535 | +0.0562 | 1665 |

Highest raw bin `0`, lowest `1`: difference +0.0206 [+0.0097, +0.0315] (differs beyond CIs: yes). Model direction agrees: S-learner yes, T-learner yes. Spearman of bin uplift vs model mean CATE: S +1.00, T +1.00.

### visit: history

| Bin | n (train+test) | Raw uplift [95% CI] | S mean CATE | T mean CATE | n in sample |
|---|---|---|---|---|---|
| (-inf, 50.298] | 12800 | +0.0544 [+0.0432, +0.0655] | +0.0589 | +0.0597 | 599 |
| (50.298, 115.28] | 12801 | +0.0638 [+0.0526, +0.0750] | +0.0587 | +0.0612 | 612 |
| (115.28, 210.81] | 12800 | +0.0549 [+0.0433, +0.0664] | +0.0515 | +0.0538 | 598 |
| (210.81, 382.032] | 12799 | +0.0567 [+0.0436, +0.0698] | +0.0561 | +0.0582 | 568 |
| (382.032, inf] | 12800 | +0.0741 [+0.0606, +0.0876] | +0.0662 | +0.0701 | 623 |

Highest raw bin `(382.032, inf]`, lowest `(-inf, 50.298]`: difference +0.0197 [+0.0022, +0.0372] (differs beyond CIs: yes). Model direction agrees: S-learner yes, T-learner yes. Spearman of bin uplift vs model mean CATE: S +0.40, T +0.70.

### Summary table

| Target | Feature | Raw uplift differs (hi vs lo bin) | S agrees | T agrees |
|---|---|---|---|---|
| conversion | history | no | yes | yes |
| conversion | recency | no | yes | yes |
| conversion | newbie | no | yes | NO |
| visit | womens | yes | yes | yes |
| visit | mens | yes | yes | yes |
| visit | history | yes | yes | yes |

## Findings

- **conversion**: S-learner top three raw features history, recency, newbie; T-learner top three history, recency, newbie; ranking Spearman (7 raw features) 0.89.
  - Backed by the raw subgroup data (raw uplift differs between highest and lowest bin beyond the Wald CI and the S-learner's direction agrees): none.
  - Raw uplift does not differ significantly across bins, so the model pattern is not confirmed: history, recency, newbie.
  - Raw uplift differs but the S-learner's direction disagrees: none.
  - T-learner direction disagrees with the raw highest-vs-lowest bins for: newbie.
- **visit**: S-learner top three raw features womens, mens, history; T-learner top three history, womens, recency; ranking Spearman (7 raw features) 0.79.
  - Backed by the raw subgroup data (raw uplift differs between highest and lowest bin beyond the Wald CI and the S-learner's direction agrees): womens, mens, history.
  - Raw uplift does not differ significantly across bins, so the model pattern is not confirmed: none.
  - Raw uplift differs but the S-learner's direction disagrees: none.
  - T-learner direction disagrees with the raw highest-vs-lowest bins for: none.
- SHAP describes what the model uses, not a causal effect of the features. No conversion learner separated from random in Phase 3 or in the repeated splits, so conversion SHAP patterns may be noise; treat conversion patterns without raw backing as noise.

## Caveats

- SHAP describes what the model uses, not a causal effect of the features. Only the raw randomized subgroup uplifts speak to the data; the features themselves were not randomized, so a subgroup difference is a difference in the email effect between kinds of customers, not an effect of changing the feature.
- No conversion learner separated from random in Phase 3 or (by the AUUC sizes) in the Phase 5a repeated splits, so conversion SHAP patterns may be noise even where they look tidy.
- Raw subgroup checks cover 6 feature-target pairs with no multiplicity correction, and the highest-vs-lowest comparison is chosen post hoc, so a 'yes' is weaker evidence than its CI suggests. A 'no' means the data cannot distinguish the bins, not that they are equal.
- Model mean CATE per bin comes from a 3,000-row sample and from models fit on the train split only; raw uplift uses train+test, so the two are not independent (the raw data includes the rows the models were trained on).
- Intent-to-treat: no information on whether emails were opened.
- Single seed, single fit; no model-fitting variability is included in any interval.
