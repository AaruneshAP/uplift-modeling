"""Tests for the Streamlit demo app and profit_calc parity against Phase 4."""

from __future__ import annotations

import ast
import json
import re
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
from streamlit_app import plain_usd, usd  # noqa: E402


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


def _collect_markdown_and_label_texts(at: AppTest) -> list[str]:
    """Collect markdown-rendered text, metric labels/deltas/help, and widget labels."""
    texts: list[str] = []
    for attr in ("markdown", "info", "warning", "success", "error", "caption"):
        for elem in getattr(at, attr):
            if elem.value:
                texts.append(str(elem.value))
    for metric in at.metric:
        if metric.label:
            texts.append(str(metric.label))
        if metric.delta:
            texts.append(str(metric.delta))
        help_text = getattr(metric.proto, "help", "")
        if help_text:
            texts.append(str(help_text))
    for attr in ("slider", "selectbox", "multiselect", "radio", "checkbox"):
        for widget in getattr(at, attr):
            if widget.label:
                texts.append(str(widget.label))
    return texts


def test_rendered_text_has_no_unescaped_dollar_signs() -> None:
    """Every markdown, callout, metric label/delta/help, and widget label escapes $ as \\$."""
    pattern = re.compile(r"(?<!\\)\$")
    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"))
    at.run(timeout=30)
    assert not at.exception

    for state_name in ("default", "response_model_96"):
        if state_name == "response_model_96":
            at.selectbox("profit_model_select").select("Response model")
            at.slider("fraction_slider").set_value(96)
            at.run(timeout=30)
            assert not at.exception

        texts = _collect_markdown_and_label_texts(at)
        assert texts, f"Expected non-empty rendered texts in state {state_name}"
        for text in texts:
            assert not pattern.search(text), f"Unescaped '$' in ({state_name}): {text!r}"

        # Confirm metric badges have color=off (2) and arrow=off (2 / NONE),
        # and no metric delta contains '$' or a backslash.
        for metric in at.metric:
            assert metric.proto.color == 2, f"Unexpected delta color on {metric.label}"
            assert metric.proto.direction == 2, f"Unexpected delta arrow on {metric.label}"
            if metric.delta:
                assert "$" not in metric.delta and "\\" not in metric.delta, metric.delta


def test_overview_formatting_and_metric_deltas_match_headline() -> None:
    """Verify negative sign placement, Spend ATE delta, and Response model bullet."""
    assert usd(-4.7) == r"-\$4.7"
    assert usd(403.4) == r"\$403.4"
    assert plain_usd(-5.0) == "-$5.0"

    headline = json.loads((APP_DIR / "assets" / "headline.json").read_text(encoding="utf-8"))
    rm = headline["base_case"]["response_model"]

    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"))
    at.run(timeout=30)
    assert not at.exception

    overview_info = str(at.info[0].value)
    assert r"[-\$4.7, \$403.4]" in overview_info
    assert r"\$-" not in overview_info
    assert r"\$-" not in str(at.warning[0].value)

    expected_rm_ci = f"[{usd(rm['ci_low'])}, {usd(rm['ci_high'])}]"
    expected_rm_diff = (
        f"**{rm['diff_vs_target_all']:+.1f}** "
        f"([{rm['diff_vs_target_all_ci_low']:+.1f}, "
        f"{rm['diff_vs_target_all_ci_high']:+.1f}]) vs. target-all"
    )
    assert expected_rm_ci in overview_info
    assert expected_rm_diff in overview_info

    for metric in at.metric:
        if metric.delta:
            assert "$" not in metric.delta and "\\" not in metric.delta, metric.delta

    spend_metric = next(m for m in at.metric if "Test Spend ATE" in m.label)
    assert spend_metric.label == r"Test Spend ATE (\$)"
    assert spend_metric.delta == "95% CI [0.0907, 0.9068]"

    # Confirm negative profit metric values place '-' before '$' with no backslash.
    at.slider("cost_slider").set_value(0.60).run(timeout=30)
    assert not at.exception
    target_all_metric = next(m for m in at.metric if m.label == "Target-All (100%) / 1,000")
    assert target_all_metric.value.startswith("-$")
    assert "\\" not in target_all_metric.value
