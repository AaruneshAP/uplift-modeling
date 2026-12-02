#!/usr/bin/env bash
# Bootstrap the Python 3.11 environment, verify lint/tests, and run the data-validation stage.
#
# Configuration environment variables:
#   VENV_DIR      Virtual environment path (default: .venv)
#   PIP_CACHE_DIR Optional pip cache directory
#   HF_HOME       Optional HuggingFace cache directory
#
# Example override for a separate drive:
#   VENV_DIR=/path/to/venvs/uplift PIP_CACHE_DIR=/path/to/cache/pip HF_HOME=/path/to/cache/huggingface bash scripts/bootstrap.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-.venv}"

if [[ -n "${PIP_CACHE_DIR:-}" ]]; then
  export PIP_CACHE_DIR
  mkdir -p "$PIP_CACHE_DIR"
fi

if [[ -n "${HF_HOME:-}" ]]; then
  export HF_HOME
  mkdir -p "$HF_HOME"
fi

find_python311() {
  if command -v py >/dev/null 2>&1 && py -3.11 --version >/dev/null 2>&1; then
    echo "py -3.11"
    return 0
  fi
  if command -v python3.11 >/dev/null 2>&1; then
    echo "python3.11"
    return 0
  fi
  if command -v python3 >/dev/null 2>&1 && python3 --version 2>&1 | grep -q "Python 3\.11\."; then
    echo "python3"
    return 0
  fi
  if command -v python >/dev/null 2>&1 && python --version 2>&1 | grep -q "Python 3\.11\."; then
    echo "python"
    return 0
  fi
  echo "ERROR: Python 3.11 is required but was not found." >&2
  return 1
}

if [[ ! -d "$VENV_DIR" ]]; then
  PYTHON_CMD="$(find_python311)"
  echo "Creating virtual environment at $VENV_DIR using $PYTHON_CMD..."
  mkdir -p "$(dirname "$VENV_DIR")"
  $PYTHON_CMD -m venv "$VENV_DIR"
fi

if [[ -f "$VENV_DIR/Scripts/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/Scripts/activate"
elif [[ -f "$VENV_DIR/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
else
  echo "ERROR: Could not find activate script inside $VENV_DIR" >&2
  exit 1
fi

echo "Active Python: $(python --version)"
if ! python --version 2>&1 | grep -q "Python 3\.11\."; then
  echo "ERROR: Expected Python 3.11 inside virtual environment." >&2
  exit 1
fi

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps --no-build-isolation

if [[ ! -f "LEARNING_NOTES.md" ]]; then
  cat <<'EOF' > LEARNING_NOTES.md
# Learning Notes (Private)

Personal study journal for the causal uplift modeling project. This file is gitignored and never committed.
EOF
  echo "Created LEARNING_NOTES.md from template."
fi

if [[ ! -f "data/raw/hillstrom.csv" ]]; then
  echo "Downloading Hillstrom dataset to data/raw/hillstrom.csv..."
  python -m uplift.data data/raw/hillstrom.csv
else
  echo "Raw dataset already present at data/raw/hillstrom.csv."
fi

echo "Running ruff lint check..."
ruff check .

echo "Running ruff format check..."
ruff format --check .

echo "Running pytest..."
pytest -q

echo "Running Phase 1 diagnostics..."
python scripts/run_phase1.py

echo "Bootstrap and Phase 1 execution completed successfully."
