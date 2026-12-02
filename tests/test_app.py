"""Tests for the Streamlit demo app and profit_calc parity against Phase 4."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from uplift.decision import n_in_prefix, profit_curve, ranked_prefix

APP_DIR = Path(__file__).resolve().parent.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from profit_calc import profit_per_1000  # noqa: E402


def _build_profit_inputs_from_frame(
    spend: np.ndarray, treatment: np.ndarray, scores: np.ndarray
) -> pd.DataFrame:
    prefix = ranked_prefix(spend, treatment, scores)
    rows = []
    for k_pct in range(1, 101):
        m = n_in_prefix(k_pct / 100.0, prefix.n)
        rows.append(
            {
                "model": "synthetic",
                "k_pct": k_pct,
                "n_targeted": int(m),
                "n_treated": int(prefix.n_t[m - 1]),
                "n_control": int(prefix.n_c[m - 1]),
                "spend_treated_sum": float(prefix.s_t[m - 1]),
                "spend_control_sum": float(prefix.s_c[m - 1]),
            }
        )
    return pd.DataFrame(rows)


def test_profit_calc_matches_decision_module_on_synthetic_frame() -> None:
    """app.profit_calc.profit_per_1000 matches src/uplift/decision.profit_curve and handles NaN."""
    rng = np.random.default_rng(7)
    n = 200
    scores = np.linspace(1.0, 0.0, n)
    treatment = rng.integers(0, 2, size=n)
    # Force top 2 rows to be treated-only so k_pct=1 has empty control arm -> NaN
    treatment[:2] = 1
    spend = rng.exponential(scale=5.0, size=n) * treatment + rng.exponential(scale=1.0, size=n)

    inputs_df = _build_profit_inputs_from_frame(spend, treatment, scores)
    margin = 0.45
    cost = 0.12

    ref_curve = profit_curve(spend, treatment, scores, margin=margin, cost=cost)
    assert profit_per_1000(inputs_df, k_pct=0, margin=margin, cost=cost) == 0.0
    assert np.isnan(profit_per_1000(inputs_df, k_pct=1, margin=margin, cost=cost))
    assert np.isnan(ref_curve[0])

    for k_pct in range(2, 101):
        got = profit_per_1000(inputs_df, k_pct=k_pct, margin=margin, cost=cost)
        expected = float(ref_curve[k_pct - 1])
        if np.isnan(expected):
            assert np.isnan(got)
        else:
            assert got == pytest.approx(expected, abs=1e-9)


def test_streamlit_app_runs_and_handles_widget_updates() -> None:
    """AppTest loads app/streamlit_app.py and reruns cleanly after slider/select updates."""
    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"))
    at.run(timeout=30)
    assert not at.exception

    # Update sliders and selectors, then rerun
    at.slider("margin_slider").set_value(0.8).run(timeout=30)
    assert not at.exception

    at.slider("cost_slider").set_value(0.25).run(timeout=30)
    assert not at.exception

    at.slider("fraction_slider").set_value(50).run(timeout=30)
    assert not at.exception

    at.selectbox("profit_model_select").select("Response model").run(timeout=30)
    assert not at.exception

    at.selectbox("qini_target").select("visit").run(timeout=30)
    assert not at.exception


def test_app_has_no_uplift_or_training_library_imports() -> None:
    """App code must not import uplift or any ML training/tracking package."""
    forbidden = {"uplift", "lightgbm", "sklearn", "causalml", "econml", "shap", "mlflow"}
    for py_file in (APP_DIR / "streamlit_app.py", APP_DIR / "profit_calc.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert forbidden.isdisjoint(imported), f"Forbidden imports in {py_file}: {imported}"
