#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-E:/venvs/uplift}"
if [[ -f "$VENV_DIR/Scripts/python.exe" ]]; then
  PYTHON_BIN="$VENV_DIR/Scripts/python.exe"
elif [[ -f "$VENV_DIR/bin/python" ]]; then
  PYTHON_BIN="$VENV_DIR/bin/python"
else
  PYTHON_BIN="python"
fi

echo "Running train_and_register with $PYTHON_BIN..."
"$PYTHON_BIN" scripts/train_and_register.py

echo "Building Docker image uplift-api:0.1.0..."
docker build -t uplift-api:0.1.0 .
echo "Docker build complete: uplift-api:0.1.0"
