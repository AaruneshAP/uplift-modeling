#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MAIN_VENV="${MAIN_VENV:-.venv}"
DRIFT_VENV="${DRIFT_VENV:-.venv-drift}"

if [[ -f "$MAIN_VENV/Scripts/python.exe" ]]; then
  MAIN_PY="$MAIN_VENV/Scripts/python.exe"
elif [[ -f "$MAIN_VENV/bin/python" ]]; then
  MAIN_PY="$MAIN_VENV/bin/python"
else
  echo "ERROR: Main venv Python not found at $MAIN_VENV. Set MAIN_VENV / DRIFT_VENV to override." >&2
  exit 1
fi

if [[ -f "$DRIFT_VENV/Scripts/python.exe" ]]; then
  DRIFT_PY="$DRIFT_VENV/Scripts/python.exe"
elif [[ -f "$DRIFT_VENV/bin/python" ]]; then
  DRIFT_PY="$DRIFT_VENV/bin/python"
else
  echo "ERROR: Drift venv Python not found at $DRIFT_VENV. Set MAIN_VENV / DRIFT_VENV to override." >&2
  exit 1
fi

echo "Step 1: Preparing drift input CSVs with $MAIN_PY..."
"$MAIN_PY" scripts/prepare_drift_inputs.py

echo "Step 2: Running Evidently drift report with $DRIFT_PY..."
"$DRIFT_PY" scripts/run_phase6_drift.py
