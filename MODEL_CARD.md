# Model Card: S-learner uplift scores on the Hillstrom email experiment

This card describes the models registered by `scripts/train_and_register.py`. They are an evaluation and portfolio exercise, not a deployed system.

## Model details

- **Registered models:** `uplift-s-learner-conversion` and `uplift-s-learner-visit`, each carrying the alias `champion` in a local MLflow registry (SQLite store). Version numbers are assigned by the registry at registration time and increase with each run; the exported `models/<target>/metadata.json` records the version, git commit, data SHA-256, training date and MLflow run id.
- **Type:** S-learner (single-model meta-learner) for the effect of an email on a binary outcome.
- **Library:** LightGBM `LGBMClassifier` (num_leaves 31, learning_rate 0.05, n_estimators 300, min_child_samples 50, random_state 42; no tuning). Pinned versions are in `requirements.txt`.
- **Features (11 covariates + treatment):** `recency`, `history`, `mens`, `womens`, `newbie`, one-hot `zip_code` (Rural, Surburban, Urban; spelled as in the source data) and one-hot `channel` (Multichannel, Phone, Web), plus a binary `treatment` column (any email = 1, No E-Mail = 0).
- **Outcome predicted:** probability of `conversion` or of `visit` (one model each).
- **Uplift (CATE) score:** `P(Y=1 | X, T=1) - P(Y=1 | X, T=0)`, obtained by scoring each customer twice with the treatment column set to 1 and to 0 and taking the difference. The serving API returns `p_treated`, `p_control` and `cate`.
- **Related models evaluated but not registered:** treated-only response model, T-, X- and DR-learners, uplift random forest (see `reports/phase3/summary.md`).

## Intended use

Ranking customers by the estimated incremental effect of an email on visiting or converting, as a demonstration of an end-to-end uplift evaluation workflow (randomization checks, uplift metrics with uncertainty, a profit simulation, a small serving prototype).

## Out-of-scope use

- Decisions about individual customers. Individual-level effects are not identified by this data, and the conversion ranking is not distinguishable from random.
- Other populations, other years or other channels; the data is one 2008 retail email campaign.
- Any use that treats the assumed margin ($0.50 per dollar of spend) or cost per contact ($0.05) as facts.
- Treating SHAP attributions or feature rankings as causal effects of the features.

## Training and evaluation data

Hillstrom email experiment: 64,000 customers randomized to Mens E-Mail (21,307), Womens E-Mail (21,387) or No E-Mail (21,306). Randomization checks passed (sample-ratio chi-square 0.2025, p = 0.9037; no covariate with |SMD| above 0.1). The two email arms are pooled into one treatment (intent-to-treat). The split is stratified on arm, 70/30, seed 42: 44,800 train and 19,200 test rows. The raw data is not distributed with this repository.

## Metrics (test set, n = 19,200; 95% arm-stratified bootstrap intervals)

AUUC is the area between the Qini curve and the random line, per row (0 means random). Scores are fixed in the bootstrap; model-fitting variability is not included.

| Target | Test ATE | S-learner AUUC | Uplift@10% | Uplift@20% | Uplift@30% |
|---|---|---|---|---|---|
| Conversion | 0.00303 [0.00009, 0.00617] | 0.00001 [-0.00058, 0.00063] | 0.00200 [-0.00895, 0.01362] | 0.00121 [-0.00652, 0.00871] | 0.00228 [-0.00397, 0.00848] |
| Visit | 0.06430 [0.05365, 0.07447] | 0.00339 [0.00138, 0.00549] | 0.12595 [0.08976, 0.15834] | 0.10502 [0.08026, 0.12647] | 0.09473 [0.07776, 0.11311] |

- **Conversion:** the S-learner's AUUC interval includes 0, as does every other model's. The conversion model should be read as not distinguishable from random ranking.
- **Visit:** the S-learner ranks better than random, but its AUUC minus the treated-only response model's is -0.00054 [-0.00247, +0.00178]; it does not reliably beat the simpler baseline.
- **Seed caveat:** seed 42 is optimistic for visit AUUC. Over split seeds 0 to 9 the S-learner's mean visit AUUC is 0.00168 (range 0.00087 to 0.00243, SD 0.00050) and its mean conversion AUUC is 0.00013 (range -0.00007 to 0.00037). The S-learner exceeded the response model's AUUC in 4 of 10 seeds for visit and 2 of 10 for conversion. The seed 0 to 9 splits overlap and are not independent experiments.
- **Explanations:** SHAP on both the S- and T-learners across 3,000 test rows for both conversion and visit (`reports/phase5/explainability.md`). For visit, the `womens`, `mens` and `history` patterns are confirmed by raw-data subgroup uplift. No conversion pattern was confirmed and conversion explanations may be noise.

## Profit analysis (ASSUMPTIONS, not data)

Revenue is the observed `spend`. **ASSUMPTION:** margin 0.5 and cost per contact $0.05. The contact fraction k is chosen on out-of-fold train scores and applied once to the test set. Incremental profit per 1,000 customers versus contacting no one:

| Policy | k | Test profit per 1,000 [95% CI] | Difference vs target-all |
|---|---:|---|---|
| Target all | 100% | 189.7 [-4.7, 403.4] | reference |
| S-learner (conversion scores) | 97% | 215.0 [28.3, 423.0] | +25.3 [-29.8, +76.3] |

The paired difference includes 0, so selective targeting is not shown to beat emailing everyone. Target-all stops being profitable when cost per contact exceeds margin x spend ATE: about $0.2397 at margin 0.5 (test spend ATE $0.4794, CI [0.0907, 0.9068]), with a wide interval. In the high-cost cells where target-all loses money, the S-learner's gain comes from contacting almost no one when the train-chosen k* is small (margin 0.3, $0.50: k* = 1%, +351.2; margin 0.5, $0.50: k* = 4%, +245.1; margin 0.3, $0.25: k* = 7%, +103.0), but in the other two loss cells (margin 0.5, $0.25 and margin 0.8, $0.50) it still picks k* = 97% (+31.3 and +53.0). Values are test profit per 1,000 relative to target-all; only the first two have a paired 95% CI that excludes 0 (grid in reports/phase4/summary.md). The headline model was chosen after seeing test-set comparisons, so the choice is not independent of the test set.

## Fairness and data considerations

- Historical 2008 retail data from one campaign; customer behaviour and email channels have changed since.
- Available features are `recency`, `history`, `mens`, `womens`, `newbie`, `zip_code` and `channel`. No sensitive-attribute or subgroup fairness analysis was done, and some of these features could act as proxies for protected characteristics. This is not an assessment that the model is fair.
- Intent-to-treat with two arms pooled: effects are of being sent an email (either kind), not of reading it, and no model here chooses between the Mens and Womens email. Per-arm results differ: for conversion, the Mens arm ATE is 0.00469 [0.00110, 0.00782] and the Womens arm ATE is 0.00137 [-0.00222, 0.00496].
- The data has no information on opt-outs, unsubscribes, or long-run customer value.

## Limitations

- One dataset and one main split; intervals exclude model-fitting variability and are computed without multiplicity correction.
- No hyperparameter tuning.
- Models are trained on conversion or visit while profit depends on spend, which is heavy-tailed.
- Offline evaluation only; no test of how scores behave on future customers. Input drift monitoring (Evidently) does not measure ranking quality; assessing uplift in practice would need a randomized holdout.
- The serving API is a prototype with no authentication.

## How to reproduce

```bash
bash scripts/bootstrap.sh
python scripts/run_phase3.py          # learner comparison
python scripts/train_and_register.py  # registers and exports the S-learners
```

See the README for the full pipeline.

## Citation

Data: K. Hillstrom. "The MineThatData E-Mail Analytics And Data Mining Challenge." MineThatData blog, 2008 (blog.minethatdata.com). S-learner: S. Künzel, J. Sekhon, P. Bickel, B. Yu. Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*, 2019.
