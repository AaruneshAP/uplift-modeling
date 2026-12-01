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
