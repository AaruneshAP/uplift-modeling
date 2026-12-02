# Causal Uplift Modeling

Reproducible, modular causal uplift modeling project built on Python 3.11.

## Phase 1: Data Validation & Randomization Diagnostics

Phase 1 ingests the Kevin Hillstrom MineThatData E-Mail Analytics dataset (64,000 customers across three arms: `Mens E-Mail`, `Womens E-Mail`, and `No E-Mail`), validates schema and dtypes, verifies experimental randomization before any modeling, and computes baseline outcome rates and naive effect previews.

### Project Layout

```text
uplift-modeling/
  configs/phase1.yaml      # Experiment configuration (seed, alpha, SMD threshold)
  scripts/bootstrap.sh     # One-command setup, lint, test, and Phase 1 run
  scripts/run_phase1.py    # Phase 1 entry point
  src/uplift/              # Modular library package (config, data, checks, report)
  tests/                   # Unit tests for data validation and statistical checks
  reports/phase1/          # Generated summary markdown and diagnostic plots
```

### Quickstart

Run everything from a clean checkout with:

```bash
bash scripts/bootstrap.sh
```

By default, `scripts/bootstrap.sh` creates a Python 3.11 virtual environment at `.venv`. You can override `VENV_DIR` (and optional cache directories `PIP_CACHE_DIR` and `HF_HOME`) via environment variables:

```bash
VENV_DIR="E:/venvs/uplift" PIP_CACHE_DIR="E:/cache/pip" HF_HOME="E:/cache/huggingface" bash scripts/bootstrap.sh
```

This creates the Python 3.11 virtual environment, installs pinned dependencies and the package in editable mode, downloads the raw dataset (gitignored under `data/raw/`), runs `ruff` lint/format checks and `pytest`, and executes `scripts/run_phase1.py` to generate `reports/phase1/summary.md`, `reports/phase1/smd_balance.png`, and `reports/phase1/outcome_rates.png`.

## Phase 6: Registry, Scoring API, Docker & Drift Monitoring

- **Model Registry (`scripts/train_and_register.py`)**: Logs S-learner runs (Phase 2 split, seed `42`) to a local SQLite MLflow store (`mlflow.db` + `mlartifacts/`), registers `uplift-s-learner-conversion` and `uplift-s-learner-visit` with alias `champion`, and exports LightGBM booster text files (`models/<target>/model.txt`) alongside `feature_columns.json` and `metadata.json`.
- **Scoring API (`src/uplift/api.py`, `Dockerfile`)**: Serves `/health`, `/model-info`, and `/score` inside `uplift-api:0.1.0` (`python:3.11-slim`, non-root user, `requirements-serve.txt` only). **Note:** This service is a local MLOps demonstration with no authentication and does not log customer payloads; offline Phase 2–5 evaluations showed conversion AUUC is not distinguishable from random targeting.
- **Drift Monitoring (`scripts/run_drift.sh`)**: Prepares reference/test/shifted inputs in the main environment (`pandas 3.x`) and runs Evidently in an isolated drift environment (`requirements-drift.txt`, `pandas 2.x`), outputting HTML reports under `reports/phase6/` (gitignored) and `reports/phase6/drift_summary.md`.

