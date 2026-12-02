# Causal Uplift Modeling on the Hillstrom Email Experiment

[![CI](https://github.com/AaruneshAP/uplift-modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/AaruneshAP/uplift-modeling/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B)](https://upliftmodeling.streamlit.app/)

An evaluation pipeline that asks which customers benefit incrementally from a marketing email, with uncertainty on every comparison, plus a small serving and monitoring prototype around it. The free-tier demo may take a moment to wake up.

## Summary

**Question.** Who is changed by an email (as opposed to who would have bought anyway), and is it worth contacting only a selected subset instead of everyone?

**Data and approach.** The Hillstrom email experiment (64,000 customers, randomized). Six rankers are compared on a held-out test set (19,200 rows): a conventional response model, S-, T-, X- and DR-learners, and an uplift random forest. Every metric carries an arm-stratified bootstrap confidence interval, and model-vs-model differences are paired.

**Honest headline.**

- The email raises visits clearly (test ATE 0.06430, 95% CI [0.05365, 0.07447]). Its effect on conversion is borderline (test ATE 0.00303, CI [0.00009, 0.00617]).
- No model's conversion ranking is distinguishable from random targeting (every AUUC interval includes 0).
- For visits, five of six models rank better than random, but no uplift learner reliably beats the simple treated-only response model.
- Selective targeting did not reliably beat emailing everyone: under an assumed 50% margin and $0.05 cost per contact, the paired profit difference against target-all has a CI that includes 0.
- Margin and cost are assumptions, not data, and the conclusion is sensitive to them.

## Data

- **Source:** the Hillstrom email experiment from the MineThatData E-Mail Analytics and Data Mining Challenge: 64,000 customers, one two-week campaign.
- **Arms:** `Mens E-Mail` (21,307), `Womens E-Mail` (21,387), `No E-Mail` (21,306).
- **Outcomes:** `visit` (overall rate 0.146781), `conversion` (0.009031) and `spend`.
- **Framing:** intent-to-treat. The two email arms are pooled into one treatment ("any email" vs "no email"); there is no flag for whether an email was opened.
- **Randomization checks** (`reports/phase1/summary.md`): the sample-ratio check against equal thirds passes (chi-square 0.2025, p = 0.9037), and none of the 11 covariates has a standardized mean difference above 0.1 (largest |SMD| 0.0088; 0 of 33 pairwise arm comparisons exceed 0.1).
- **Availability:** the raw data is not included in this repository. The bootstrap script downloads it into `data/raw/` (gitignored). Check the publisher's terms before reusing it; no explicit licence for the dataset was found. No Criteo data is used.

## Method

- **Split and seeds.** One 70/30 split stratified on arm (seed 42): 44,800 train and 19,200 test rows. A repeat over split seeds 0 to 9 checks how much conclusions depend on the split.
- **Learners** (LightGBM with fixed hyperparameters, no tuning):
  - *Response model*: treated-only classifier ranked by P(outcome). The "typical marketer" baseline; it ranks by baseline propensity, not by effect.
  - *S-learner*: one model with treatment as a feature; CATE is the difference of two predictions.
  - *T-learner*: separate treated and control models.
  - *X-learner*: imputed individual effects regressed on covariates and blended with the (constant) propensity.
  - *DR-learner*: doubly robust pseudo-outcomes with 5-fold cross-fitting (EconML).
  - *Uplift random forest*: KL-divergence splitting (CausalML).
- **Metrics.** Qini curve and AUUC (area between the Qini curve and the random line, per row; 0 means random) and uplift@10/20/30%. Implemented from scratch and cross-checked against scikit-uplift.
- **Uncertainty.** 500 arm-stratified bootstrap resamples of the test set; the same resamples are used for every model, so differences are paired. Models are not refit inside the bootstrap, so intervals exclude model-fitting variability.
- **Profit simulation.** Revenue is observed `spend`. Margin (0.5) and cost per contact ($0.05) are assumptions. The contact fraction k is chosen on 5-fold out-of-fold train scores and evaluated once on test. Incremental profit is estimated from the randomized difference in means inside the targeted set.

## Results

All numbers are on the seed-42 test split unless stated. Brackets are 95% bootstrap intervals.

| Quantity | Conversion | Visit |
|---|---|---|
| Test ATE | 0.00303 [0.00009, 0.00617] | 0.06430 [0.05365, 0.07447] |
| AUUC, response model | 0.00014 [-0.00041, 0.00068] | 0.00393 [0.00203, 0.00565] |
| AUUC, S-learner | 0.00001 [-0.00058, 0.00063] | 0.00339 [0.00138, 0.00549] |
| AUUC, T-learner | 0.00002 [-0.00056, 0.00061] | 0.00236 [0.00027, 0.00423] |
| AUUC, X-learner | 0.00003 [-0.00055, 0.00076] | 0.00214 [0.00023, 0.00408] |
| AUUC, DR-learner | 0.00042 [-0.00022, 0.00105] | 0.00194 [-0.00004, 0.00364] |
| AUUC, uplift forest | 0.00005 [-0.00055, 0.00069] | 0.00280 [0.00094, 0.00471] |
| Seed 0-9 ATE, mean (range) | 0.00475 (0.00311 to 0.00694) | 0.06019 (0.05688 to 0.06344) |
| Seed 0-9 AUUC, response / S-learner (mean) | 0.00021 / 0.00013 | 0.00160 / 0.00168 |

Seed 42 is optimistic for visit AUUC: the response model's 0.00393 is above its seed 0-9 range (0.00045 to 0.00249), so the seed-averaged figures are the better guide. The seed-averaged AUUCs are tiny for conversion, and the S-learner beats the response model's AUUC in only 2 of 10 seeds for conversion and 4 of 10 for visit.

Profit per 1,000 customers vs contacting no one (assumed margin 0.5, cost $0.05; train-chosen k):

| Policy | k | Test profit per 1,000 | Difference vs target-all (paired) |
|---|---:|---|---|
| Target all | 100% | 189.7 [-4.7, 403.4] | reference |
| S-learner | 97% | 215.0 [28.3, 423.0] | +25.3 [-29.8, +76.3] |
| Response model | 96% | 176.3 [-18.0, 390.3] | -13.4 [-34.0, +8.5] |

The S-learner vs response-model difference is +38.7 [-15.6, +93.4]. Emailing everyone is itself not distinguishable from contacting no one in this base case, and target-all stops paying off at a cost per contact of about $0.24 (0.5 x the test spend ATE of $0.4794, CI [0.0907, 0.9068]); across the ten split seeds that break-even ranges from $0.1151 to $0.4022.

**What this does and does not show**

- The email has a clear average effect on visits and a borderline one on conversion; the data cannot support a confident claim about who responds incrementally in terms of conversion.
- Visit ranking carries real signal, but a plain response model is as good as any uplift learner here. A ranking by control-only propensity (no-email baseline) also beats random (AUUC 0.00173 [0.00006, 0.00360]), so baseline propensity explains some of the visit signal, though the correlation with the response model is moderate (Spearman 0.6555).
- Selective targeting has a positive point estimate for the S-learner in the base case, but the paired interval includes 0. Where emailing everyone is profitable, targeting did not reliably add to it.
- SHAP was used to inspect both the S- and T-learners on 3,000 test rows for both conversion and visit (`reports/phase5/explainability.md`). Only patterns confirmed by raw-data subgroup uplift are reported as supported: for visit, the `womens`, `mens` and `history` patterns; no conversion pattern was confirmed and conversion explanations may be noise. SHAP describes what the model uses, not a causal effect of the features.
- Per-arm analysis: the Mens email drives most of the conversion effect (ATE 0.00469 [0.00110, 0.00782]); for the Womens email the interval includes 0 (0.00137 [-0.00222, 0.00496]).
- Nothing here tests behaviour on future customers; this is one historical experiment and one dataset.

## Beyond the notebook

- **Tracking and registry (MLflow).** `scripts/train_and_register.py` trains S-learners for conversion and visit on the seed-42 split, logs parameters, metrics and lineage tags (git commit, data hash, library versions) to a local SQLite store, registers `uplift-s-learner-conversion` and `uplift-s-learner-visit`, and sets the alias `champion`. It then exports the LightGBM booster, feature list and metadata under `models/`.
- **Scoring service (prototype).** `src/uplift/api.py` is a FastAPI app with `/health`, `/model-info` and `/score`. `/score` takes one customer's covariates and returns `p_treated`, `p_control` and their difference (`cate`). Inputs are validated strictly (`recency` 1 to 12, binary flags, fixed category sets, no extra fields, no NaN or Inf); invalid requests return 422 with a sanitized error body. It has no authentication and does not log payloads. It is a demonstration, and given the conversion results above its scores should not drive decisions.
- **Docker.** A `python:3.11-slim` image with only the serving dependencies, a non-root user and a health check.
- **CI.** GitHub Actions on Python 3.11 runs `ruff check`, `ruff format --check` and `pytest` (65 tests) on every push and pull request to `main`.
- **Drift monitoring.** Evidently compares train features against the test split and against a deliberately shifted copy (`reports/phase6/drift_summary.md`): 0 of 13 columns drift on the real test split, 4 of 13 on the simulated shift (two of those only just cross the threshold). It runs in a separate environment because Evidently needs pandas 2.x while the main environment uses pandas 3.x. It checks input drift only, not ranking quality.
- **Streamlit demo.** [upliftmodeling.streamlit.app](https://upliftmodeling.streamlit.app/) shows Qini curves and an interactive profit simulator with adjustable margin and cost. It is aggregate-only: precomputed cumulative tables in `app/assets/`, no customer rows, no model inference. The export script enforces a column blocklist and a row cap.

## Reproduce

**Prerequisites:** Python 3.11, a POSIX-style shell (Git Bash, macOS or Linux) and network access for the dataset download. Docker is needed only for the image.

```bash
# One command: virtual environment, pinned dependencies, dataset download,
# lint, tests, and the data-validation stage
bash scripts/bootstrap.sh
source .venv/bin/activate          # on Git Bash for Windows: source .venv/Scripts/activate
```

Run the stages in order (each writes to `reports/`):

```bash
python scripts/run_phase2.py              # split and response-model baseline
python scripts/run_phase3.py              # uplift learners vs baseline
python scripts/run_phase4.py              # profit simulation (caches scores in data/cache/)
python scripts/run_phase5_robustness.py   # seed stability, per-arm, deciles (--quick for 3 seeds)
python scripts/run_phase5_explain.py      # SHAP and raw-data subgroup check
python scripts/train_and_register.py      # MLflow registry and model export
python scripts/export_demo_assets.py      # aggregate demo assets (needs the stage-4 cache and the reports above)
```

Tests, API, demo, image and drift check:

```bash
pytest -q
MODEL_DIR=models uvicorn uplift.api:app --port 8000      # after train_and_register.py
streamlit run app/streamlit_app.py
bash scripts/build_docker.sh                             # trains, registers, builds uplift-api:0.1.0
# Drift needs a second environment with requirements-drift.txt:
python3.11 -m venv .venv-drift
.venv-drift/bin/pip install -r requirements-drift.txt   # Git Bash on Windows: .venv-drift/Scripts/pip
bash scripts/run_drift.sh                               # defaults: MAIN_VENV=.venv, DRIFT_VENV=.venv-drift
```

Example request: `curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{"target":"visit","recency":3,"history":120.5,"mens":1,"womens":0,"newbie":0,"zip_code":"Urban","channel":"Web"}'`

## Repository layout

```text
src/uplift/     library: data, checks, features, learners, metrics, bootstrap, decision, explain, registry, api
scripts/        stage entry points, bootstrap, Docker build, drift runner
tests/          unit and API tests (65)
configs/        experiment configuration (seed, alpha, SMD threshold, data path)
reports/        generated summaries and figures per stage (phase1 to phase6)
app/            Streamlit demo and its aggregate-only assets
.github/        CI workflow
Dockerfile      scoring-service image
```

Further detail: [MODEL_CARD.md](MODEL_CARD.md).

## Limitations

- One dataset, one split for the main results; the repeated splits overlap and are not independent experiments.
- Intent-to-treat only: effects are of being sent an email, not of reading it, and the two email arms are pooled, so a policy cannot choose which email to send.
- Margin and cost per contact are assumptions; profit conclusions depend on them and `spend` is heavy-tailed, so profit intervals are wide.
- Bootstrap intervals hold scores and the chosen k fixed; they exclude model-fitting variability. Many comparisons are made without multiplicity correction.
- No hyperparameter tuning, and models are trained on conversion or visit while profit is computed from spend.
- The headline model (S-learner) was picked after looking at test-set comparisons, so that choice is not independent of the test set.
- Historical 2008 retail data; nothing here shows how a policy would behave on other populations or years.

## References

- S. Künzel, J. Sekhon, P. Bickel, B. Yu. Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*, 2019. (S-, T- and X-learners)
- E. Kennedy. Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics*, 2023. (DR-learner)
- P. Rzepakowski, S. Jaroszewicz. Decision trees for uplift modeling with single and multiple treatments. *Knowledge and Information Systems*, 2012. (uplift forest)
- N. Radcliffe. Using control groups to target on predicted lift: building and assessing uplift models. *Direct Marketing Analytics Journal*, 2007. (Qini curve)
- G. Ke et al. LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*, 2017.
- S. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. *NeurIPS*, 2017. (SHAP)
- B. Efron. Bootstrap methods: another look at the jackknife. *Annals of Statistics*, 1979.
- E. B. Wilson. Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 1927. (Wilson intervals for outcome rates)
- Software: EconML (DR-learner), CausalML (uplift forest), scikit-uplift (dataset fetch and metric cross-check), MLflow, FastAPI, Evidently, Streamlit. Versions are pinned in `requirements*.txt`.

## Data citation and terms

K. Hillstrom. "The MineThatData E-Mail Analytics And Data Mining Challenge." MineThatData blog, 2008 (blog.minethatdata.com). The dataset is not redistributed here; no explicit licence for it was found, so check the publisher's terms before reuse.
