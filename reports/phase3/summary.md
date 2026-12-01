# Phase 3 Summary: Uplift Learners vs Response Model

Test set: 19200 rows (same 70/30 arm-stratified split, seed 42, as Phase 2). Treatment = any email vs No E-Mail (intent-to-treat). Bootstrap: 500 arm-stratified resamples of the test set, seed 42, 95% percentile intervals; the same resamples are used for every model, so differences are paired. AUUC is the area between the Qini curve and the random line divided by n (0 = random). Models are not refit inside the bootstrap.

## Learner comparison: conversion

| Model | AUUC | Uplift@10% | Uplift@20% | Uplift@30% | AUUC diff vs response (paired) |
|---|---|---|---|---|---|
| Random targeting (uplift@k = test ATE) | 0 | 0.00303 [0.00009, 0.00617] | 0.00303 [0.00009, 0.00617] | 0.00303 [0.00009, 0.00617] | n/a |
| Response model (Phase 2) | 0.00014 [-0.00041, 0.00068] | 0.01178 [-0.00015, 0.02191] | 0.00460 [-0.00315, 0.01255] | 0.00507 [-0.00148, 0.01124] | 0 (reference) |
| S-learner | 0.00001 [-0.00058, 0.00063] | 0.00200 [-0.00895, 0.01362] | 0.00121 [-0.00652, 0.00871] | 0.00228 [-0.00397, 0.00848] | -0.00013 [-0.00071, +0.00043] |
| T-learner | 0.00002 [-0.00056, 0.00061] | 0.00453 [-0.00599, 0.01403] | 0.00112 [-0.00659, 0.00882] | 0.00222 [-0.00383, 0.00846] | -0.00013 [-0.00067, +0.00047] |
| X-learner | 0.00003 [-0.00055, 0.00076] | 0.00612 [-0.00408, 0.01631] | 0.00302 [-0.00416, 0.01096] | 0.00320 [-0.00271, 0.00960] | -0.00011 [-0.00078, +0.00060] |
| DR-learner | 0.00042 [-0.00022, 0.00105] | 0.00806 [-0.00157, 0.01896] | 0.00678 [-0.00090, 0.01350] | 0.00504 [-0.00021, 0.01085] | +0.00028 [-0.00042, +0.00091] |
| Uplift forest | 0.00005 [-0.00055, 0.00069] | 0.00597 [-0.00446, 0.01583] | 0.00233 [-0.00443, 0.00955] | 0.00286 [-0.00245, 0.00852] | -0.00009 [-0.00078, +0.00059] |

## Learner comparison: visit

| Model | AUUC | Uplift@10% | Uplift@20% | Uplift@30% | AUUC diff vs response (paired) |
|---|---|---|---|---|---|
| Random targeting (uplift@k = test ATE) | 0 | 0.06430 [0.05365, 0.07447] | 0.06430 [0.05365, 0.07447] | 0.06430 [0.05365, 0.07447] | n/a |
| Response model (Phase 2) | 0.00393 [0.00203, 0.00565] | 0.11325 [0.07585, 0.14700] | 0.08923 [0.06261, 0.11110] | 0.08788 [0.06783, 0.10543] | 0 (reference) |
| S-learner | 0.00339 [0.00138, 0.00549] | 0.12595 [0.08976, 0.15834] | 0.10502 [0.08026, 0.12647] | 0.09473 [0.07776, 0.11311] | -0.00054 [-0.00247, +0.00178] |
| T-learner | 0.00236 [0.00027, 0.00423] | 0.12374 [0.08886, 0.15148] | 0.08621 [0.06198, 0.10910] | 0.08406 [0.06453, 0.10267] | -0.00157 [-0.00401, +0.00075] |
| X-learner | 0.00214 [0.00023, 0.00408] | 0.11345 [0.08056, 0.14441] | 0.09445 [0.07241, 0.11668] | 0.08676 [0.06731, 0.10323] | -0.00180 [-0.00411, +0.00047] |
| DR-learner | 0.00194 [-0.00004, 0.00364] | 0.09213 [0.05630, 0.12622] | 0.09735 [0.07452, 0.12049] | 0.07877 [0.05963, 0.09579] | -0.00200 [-0.00435, +0.00015] |
| Uplift forest | 0.00280 [0.00094, 0.00471] | 0.09442 [0.06413, 0.12590] | 0.08941 [0.06749, 0.11015] | 0.08138 [0.06314, 0.09851] | -0.00113 [-0.00361, +0.00146] |

## Phase 2 visit diagnostic: is the visit result baseline propensity?

Spearman rank correlations of test-set scores (visit):

| Pair | Spearman rho |
|---|---:|
| Response model vs control-only propensity | 0.6555 |
| Response model vs T-learner CATE | 0.2818 |
| Control-only propensity vs T-learner CATE | -0.3807 |

AUUC on visit (95% bootstrap CI):

| Ranking | AUUC | AUUC diff vs response model (paired) |
|---|---|---|
| Response model (treated-only) | 0.00393 [0.00203, 0.00565] | 0 |
| Control-only propensity | 0.00173 [0.00006, 0.00360] | -0.00221 [-0.00359, -0.00066] |
| T-learner CATE | 0.00236 [0.00027, 0.00423] | -0.00157 [-0.00401, +0.00075] |

- Response-model vs control-only propensity scores: Spearman rho = 0.656 (threshold used for 'high': 0.7).
- Propensity-only ranking has AUUC 0.00173 [0.00006, 0.00360] (CI excludes 0); response model minus propensity AUUC = +0.00221, paired CI [+0.00066, +0.00359] (excludes 0).
- The correlation is not high, so baseline propensity alone does not obviously explain the response model's ranking.
- The T-learner CATE correlates -0.381 with baseline propensity and +0.282 with the response model, so the CATE ranking is a different ranking from both.
- Caveat: this is correlational. The intervals do not include model-fitting variability, and a high propensity-uplift correlation can also reflect a real multiplicative email effect, so the data cannot fully separate the two explanations.

## Limitations

- Intent-to-treat only: Hillstrom has no exposure flag, so effects are of being sent an email, not of reading it.
- Bootstrap CIs resample the test set with fixed scores. Models are not refit, so the intervals do not capture model-fitting variability.
- No hyperparameter tuning; all LightGBM models use fixed settings. The uplift forest is from causalml (scikit-uplift 0.5.1 has none) and uses its default max_features.
- One dataset (Hillstrom), one split.
- Multiple comparisons: 5 learners x 3 cutoffs x 2 outcomes are compared without adjustment, so a few intervals that exclude 0 may be chance.
- Learner selection: no learner was selected on the test set; any later use of a learner for decisions must be pre-specified or chosen on training data.

## Findings (from the numbers above)

- **conversion**: test ATE 0.00303 [0.00009, 0.00617].
  - AUUC significantly above random (CI excludes 0): none.
  - AUUC significantly above the response model (paired CI excludes 0): none.
  - Weak or indistinguishable from random (AUUC CI includes 0 or point <= 0): Response model (Phase 2), S-learner, T-learner, X-learner, DR-learner, Uplift forest.
  - Highest point-estimate AUUC among learners: DR-learner (0.00042 [-0.00022, 0.00105]); response model 0.00014 [-0.00041, 0.00068].
- **visit**: test ATE 0.06430 [0.05365, 0.07447].
  - AUUC significantly above random (CI excludes 0): S-learner (0.00339 [0.00138, 0.00549]), T-learner (0.00236 [0.00027, 0.00423]), X-learner (0.00214 [0.00023, 0.00408]), Uplift forest (0.00280 [0.00094, 0.00471]).
  - AUUC significantly above the response model (paired CI excludes 0): none.
  - Weak or indistinguishable from random (AUUC CI includes 0 or point <= 0): DR-learner.
  - Highest point-estimate AUUC among learners: S-learner (0.00339 [0.00138, 0.00549]); response model 0.00393 [0.00203, 0.00565].
  - S-learner: uplift@10, uplift@20, uplift@30 significantly above test ATE (paired CI).
  - T-learner: uplift@10, uplift@20, uplift@30 significantly above test ATE (paired CI).
  - X-learner: uplift@10, uplift@20, uplift@30 significantly above test ATE (paired CI).
  - DR-learner: uplift@20 significantly above test ATE (paired CI).
  - Uplift forest: uplift@10, uplift@20, uplift@30 significantly above test ATE (paired CI).

![Qini by learner](qini_by_learner.png)
