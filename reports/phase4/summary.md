# Phase 4 Summary: From Scores to a Targeting Decision

## Assumptions (not estimated from data)

- **Margin = 0.5 (ASSUMPTION)**: fraction of observed `spend` that is profit.
- **Cost per contact = $0.05 (ASSUMPTION)**: dollars per email sent.
- Sensitivity grid (ASSUMPTION): margin in [0.3, 0.5, 0.8], cost per contact in ['$0.01', '$0.05', '$0.10', '$0.25', '$0.50'].
- Revenue is the observed `spend` column (dollars); no value per conversion is invented.
- Every profit number below is *incremental* profit versus contacting no one, in dollars per 1,000 customers, and is conditional on the ASSUMPTION values stated for it.

## Method

- Split: same 70/30 arm-stratified split (seed 42) as Phases 2 and 3: 44800 train, 19200 test rows. Treatment = any email vs No E-Mail (intent-to-treat).
- Policy: contact the top fraction k of customers ranked by score; the rest get nothing.
- Estimated incremental profit of a set S = `n_S * [margin * (mean spend treated in S - mean spend control in S) - cost]`, from the randomized difference in means within S; NaN (excluded) if S lacks treated or control rows.
- Out-of-fold scores: 5-fold cross-fitting on TRAIN only, arm-stratified, seed 42; each row is scored by a model that did not see it. Models: response model (Phase 2, treated rows only), S-, T-, X-, DR-learners and uplift forest, all on the conversion target with the Phase 2/3 hyperparameters.
- k* = argmax of the train profit curve over k = 1%..100% (step 1%); k* = 0% if no fraction has positive estimated profit. k* is then applied once to the test scores. Test scores come from models refit on the full train set (Phase 3 did not save its scores, so they were refit with identical settings).
- Test CIs: 500 arm-stratified bootstrap resamples of the test set, seed 42, percentile 95% intervals, scores and k* fixed; the same resamples are used for every quantity so differences are paired.
- **Headline model: S-learner.** The S-learner was chosen as the headline model because it is the simplest learner and had the highest visit AUUC among the learners in Phase 3; on conversion no learner separated from random. Phase 3 results informed this choice, so it was not chosen blind of the data. All models are reported.

## Base case results (ASSUMPTION: margin 0.5, cost $0.05 per contact)

Test incremental profit per 1,000 customers vs contacting no one, 95% bootstrap CI. Differences are paired.

| Policy | k* (train) | Train est. profit/1,000 at k* | Test profit/1,000 | Diff vs target-all | Diff vs response model |
|---|---:|---:|---|---|---|
| No contact | 0% | 0.0 | 0.0 | -189.7 [-403.4, +4.7] | -176.3 [-390.3, +18.0] |
| Target all | 100% | 273.5 | 189.7 [-4.7, 403.4] | 0 (reference) | +13.4 [-8.5, +34.0] |
| Response model | 96% | 277.4 | 176.3 [-18.0, 390.3] | -13.4 [-34.0, +8.5] | 0 (reference) |
| **S-learner (headline)** | 97% | 283.6 | 215.0 [28.3, 423.0] | +25.3 [-29.8, +76.3] | +38.7 [-15.6, +93.4] |
| T-learner | 100% | 273.5 | 189.7 [-4.7, 403.4] | +0.0 [-0.0, +0.0] | +13.4 [-8.5, +34.0] |
| X-learner | 100% | 273.5 | 189.7 [-4.7, 403.4] | -0.0 [-0.0, +0.0] | +13.4 [-8.5, +34.0] |
| DR-learner | 100% | 273.5 | 189.7 [-4.7, 403.4] | -0.0 [-0.0, +0.0] | +13.4 [-8.5, +34.0] |
| Uplift forest | 95% | 280.2 | 164.4 [-16.7, 365.0] | -25.3 [-89.0, +29.8] | -11.9 [-72.5, +47.1] |

(a) model vs target-all, (b) model vs response model, (c) target-all vs no contact: +189.7 [-4.7, +403.4] dollars per 1,000 customers.

## Break-even cost of target-all

Target-all stops being profitable when cost per contact exceeds `margin * ATE(spend)`. Test ATE on spend = $0.4794 per customer [0.0907, 0.9068] (train ATE $0.6471).

| Margin (ASSUMPTION) | Break-even cost per contact ($) |
|---:|---|
| 0.3 | 0.1438 [0.0272, 0.2720] |
| 0.5 | 0.2397 [0.0453, 0.4534] |
| 0.8 | 0.3835 [0.0726, 0.7255] |

Base case: break-even cost = $0.2397 per contact; the assumed $0.05 is below it.

## Sensitivity grid (ASSUMPTION: margin x cost)

Each cell: train-chosen k* / test profit per 1,000 customers minus target-all (point estimate; `*` = paired 95% CI of the difference excludes 0). Target-all test profit per 1,000 is in the last block. Cells use the ASSUMPTION values in the row and column headers.

**S-learner**

| Margin \ Cost | $0.01 | $0.05 | $0.10 | $0.25 | $0.50 |
|---|---|---|---|---|---|
| 0.3 | 97% / +14.6 | 97% / +15.8 | 97% / +17.3 | 7% / +103.0 | 1% / +351.2* |
| 0.5 | 97% / +24.1 | 97% / +25.3 | 97% / +26.8 | 97% / +31.3 | 4% / +245.1* |
| 0.8 | 97% / +38.3 | 97% / +39.5 | 97% / +41.0 | 97% / +45.5 | 97% / +53.0 |

**Response model**

| Margin \ Cost | $0.01 | $0.05 | $0.10 | $0.25 | $0.50 |
|---|---|---|---|---|---|
| 0.3 | 96% / -8.8 | 96% / -7.2 | 96% / -5.2 | 19% / +96.8 | 2% / +362.5* |
| 0.5 | 96% / -15.0 | 96% / -13.4 | 96% / -11.4 | 96% / -5.4 | 3% / +279.3* |
| 0.8 | 96% / -24.2 | 96% / -22.6 | 96% / -20.6 | 96% / -14.6 | 19% / +123.0 |

**Target-all test profit per 1,000 customers**

| Margin \ Cost | $0.01 | $0.05 | $0.10 | $0.25 | $0.50 |
|---|---|---|---|---|---|
| 0.3 | 133.8 | 93.8 | 43.8 | -106.2 | -356.2 |
| 0.5 | 229.7 | 189.7 | 139.7 | -10.3 | -260.3 |
| 0.8 | 373.5 | 333.5 | 283.5 | 133.5 | -116.5 |

![Sensitivity: headline minus target-all](sensitivity.png)

Cells marked * are those where the paired CI excludes 0. All point estimates are non-negative, but this should not be read as a robust advantage: k* was chosen on train and the S-learner curve has a spike near 97%.

## Findings (from the numbers above)

- Base case, target-all vs no contact: +189.7 [-4.7, +403.4] dollars per 1,000 customers; the CI includes 0.
- Response model: k* = 96%; test profit 176.3 [-18.0, 390.3]; vs target-all not distinguishable (-13.4).
- S-learner: k* = 97%; test profit 215.0 [28.3, 423.0]; vs target-all not distinguishable (+25.3); vs response model not distinguishable (+38.7).
- T-learner: k* = 100%; test profit 189.7 [-4.7, 403.4]; vs target-all not distinguishable (+0.0); vs response model not distinguishable (+13.4).
- X-learner: k* = 100%; test profit 189.7 [-4.7, 403.4]; vs target-all not distinguishable (-0.0); vs response model not distinguishable (+13.4).
- DR-learner: k* = 100%; test profit 189.7 [-4.7, 403.4]; vs target-all not distinguishable (-0.0); vs response model not distinguishable (+13.4).
- Uplift forest: k* = 95%; test profit 164.4 [-16.7, 365.0]; vs target-all not distinguishable (-25.3); vs response model not distinguishable (-11.9).
- Train-estimated profit at k* exceeded test profit for 6 of 6 models with k* > 0 (model: train estimate vs test, dollars per 1,000): Response model 277.4 vs 176.3; S-learner 283.6 vs 215.0; T-learner 273.5 vs 189.7; X-learner 273.5 vs 189.7; DR-learner 273.5 vs 189.7; Uplift forest 280.2 vs 164.4.
- Most of this gap is a train/test difference in the average effect, not selection: target-all, which involves no selection, shows the same gap (train 273.5 vs test 189.7, difference +83.8). Train ATE on spend is $0.6471 vs test $0.4794; margin * (train ATE - test ATE) * 1000 = +83.8, which reproduces that gap.
- Extra gap beyond the ATE difference (model's train-test gap minus target-all's gap; only this part can be selection optimism, dollars per 1,000): Response model +17.3; S-learner -15.2; Uplift forest +31.9. These extra gaps are small relative to the ATE-driven gap and not consistently positive. Models with k* = 100% have no extra gap by construction. The test number is the one to quote.
- T-learner, X-learner, DR-learner chose k* = 100%, so they equal target-all and are not independent evidence.
- Headline gain over target-all has a CI excluding 0 at (margin 0.3, $0.50): +351.2 per 1,000 (train k* = 1%). Target-all loses money in this cell (-356.2 per 1,000), so the gain comes from contacting almost no one (train k* = 1%).
- Headline gain over target-all has a CI excluding 0 at (margin 0.5, $0.50): +245.1 per 1,000 (train k* = 4%). Target-all loses money in this cell (-260.3 per 1,000), so the gain comes from contacting almost no one (train k* = 4%).
- S-learner cells with train k* > 0 but negative test profit (margin, cost: k*, test profit per 1,000): (0.3, $0.25): 7%, -3.2; (0.3, $0.50): 1%, -5.0; (0.5, $0.50): 4%, -15.2; (0.8, $0.50): 97%, -63.4. A train-chosen policy can lose money on test when the train and test average effects differ.
- Break-even cost of target-all at base margin: $0.2397 per contact [0.0453, 0.4534].
- Grid, S-learner vs target-all: beats it with CI excluding 0 in: (m=0.3, $0.50), (m=0.5, $0.50). Is beaten by it with CI excluding 0 in: none.
- Grid cells where target-all itself has negative test profit (point estimate): (m=0.3, $0.25), (m=0.3, $0.50), (m=0.5, $0.25), (m=0.5, $0.50), (m=0.8, $0.50). There the best policy is to contact no one, and any model whose train k* is 0% looks 'better' than target-all only because it declines to contact.
- Grid, Response model vs target-all: beats it with CI excluding 0 in: (m=0.3, $0.50), (m=0.5, $0.50). Is beaten by it with CI excluding 0 in: none.
- No cell where target-all is profitable has S-learner beating it with a CI excluding 0: where emailing everyone makes money, targeting a fraction does not reliably add to it in this grid.

## Limitations

- Spend is heavy-tailed (most customers spend 0; a few spend a lot), so difference-in-means profit estimates and their bootstrap CIs are noisy and driven by a few customers.
- Margin and cost per contact are ASSUMPTIONS, not data. All profit numbers depend on them; see the sensitivity grid and break-even cost.
- Static data, no live feed: one historical experiment, one 70/30 split; nothing here tests how the policy would behave on future customers.
- Intent-to-treat: the effect is of being sent an email, not of reading it; Hillstrom has no exposure flag.
- The Mens and Womens email arms are pooled into one treatment, so the policy cannot choose which email to send.
- Scores are trained on conversion, not spend, while profit is computed from spend; a model for spend or expected profit might rank differently.
- k* is chosen on train only (out-of-fold scores) and evaluated once on test, but the headline model was chosen after seeing Phase 3 results, so that choice is not independent of the test set.
- Bootstrap CIs resample the test set with fixed scores and fixed k*; they exclude model-fitting variability and the variability of the chosen k*.
- Hillstrom is an email marketing experiment; the method is framed generally as 'who benefits from an intervention', and the dollar figures are specific to this dataset and the assumed margin and cost.
- Multiple comparisons: six models and a 15-cell grid are examined without adjustment.

![Test profit curves](profit_curves.png)
