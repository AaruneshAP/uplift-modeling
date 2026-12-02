"""Tests for exported aggregate demo assets under app/assets/."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ASSETS_DIR = Path(__file__).resolve().parent.parent / "app" / "assets"
EXPECTED_MODELS = {
    "Response model",
    "S-learner",
    "T-learner",
    "X-learner",
    "DR-learner",
    "Uplift forest",
}
FORBIDDEN_COLS = {
    "customer_id",
    "id",
    "row_id",
    "recency",
    "history",
    "history_segment",
    "mens",
    "womens",
    "zip_code",
    "newbie",
    "channel",
    "segment",
    "arm",
    "treatment",
    "visit",
    "conversion",
    "spend",
}


def _recompute_profit_per_1000(row: pd.Series, n_test: int, margin: float, cost: float) -> float:
    mean_t = float(row["spend_treated_sum"]) / float(row["n_treated"])
    mean_c = float(row["spend_control_sum"]) / float(row["n_control"])
    return 1000.0 * (margin * (mean_t - mean_c) - cost) * float(row["n_targeted"]) / float(n_test)


def test_assets_directory_has_only_expected_three_files() -> None:
    """app/assets/ contains strictly the three aggregate asset files."""
    files = sorted(p.name for p in ASSETS_DIR.iterdir())
    assert files == ["headline.json", "profit_inputs.csv", "qini_curves.csv"]


def test_qini_curves_schema_and_ranges() -> None:
    """qini_curves.csv has valid schema, 101-point grid, both targets, and <= 2,000 rows."""
    df = pd.read_csv(ASSETS_DIR / "qini_curves.csv")
    assert list(df.columns) == ["target", "model", "q", "qini"]
    assert len(df) <= 2000
    assert len(df) == 2 * len(EXPECTED_MODELS) * 101
    assert set(df["target"].unique()) == {"conversion", "visit"}
    assert set(df["model"].unique()) == EXPECTED_MODELS
    assert df["q"].min() == pytest.approx(0.0)
    assert df["q"].max() == pytest.approx(1.0)
    assert df["qini"].notna().all()
    assert FORBIDDEN_COLS.isdisjoint({c.lower() for c in df.columns})


def test_profit_inputs_schema_monotonicity_and_phase4_reconciliation() -> None:
    """profit_inputs.csv counts are monotone and reconcile exactly with Phase 4 profits."""
    df = pd.read_csv(ASSETS_DIR / "profit_inputs.csv")
    headline = json.loads((ASSETS_DIR / "headline.json").read_text(encoding="utf-8"))
    test_n = int(headline["test_n"])

    assert list(df.columns) == [
        "model",
        "k_pct",
        "n_targeted",
        "n_treated",
        "n_control",
        "spend_treated_sum",
        "spend_control_sum",
    ]
    assert len(df) <= 2000
    assert len(df) == len(EXPECTED_MODELS) * 100
    assert set(df["model"].unique()) == EXPECTED_MODELS
    assert FORBIDDEN_COLS.isdisjoint({c.lower() for c in df.columns})

    for model, group in df.groupby("model"):
        g = group.sort_values("k_pct")
        assert list(g["k_pct"]) == list(range(1, 101))
        assert (g["n_treated"] + g["n_control"] == g["n_targeted"]).all(), model
        assert g["n_targeted"].is_monotonic_increasing, model
        assert g["n_treated"].is_monotonic_increasing, model
        assert g["n_control"].is_monotonic_increasing, model
        assert int(g.loc[g["k_pct"] == 100, "n_targeted"].iloc[0]) == test_n, model

    margin = float(headline["assumptions"]["margin"])
    cost = float(headline["assumptions"]["cost_per_contact"])

    # Target-all at k_pct = 100 is identical across models -> 189.7 per 1,000
    for model in EXPECTED_MODELS:
        row_all = df[(df["model"] == model) & (df["k_pct"] == 100)].iloc[0]
        assert _recompute_profit_per_1000(row_all, test_n, margin, cost) == pytest.approx(
            189.7, abs=0.05
        )

    s_row = df[(df["model"] == "S-learner") & (df["k_pct"] == 97)].iloc[0]
    assert _recompute_profit_per_1000(s_row, test_n, margin, cost) == pytest.approx(215.0, abs=0.05)

    r_row = df[(df["model"] == "Response model") & (df["k_pct"] == 96)].iloc[0]
    assert _recompute_profit_per_1000(r_row, test_n, margin, cost) == pytest.approx(176.3, abs=0.05)


def test_headline_json_contents() -> None:
    """headline.json includes test N, ATEs, assumptions, Phase 4 base case, and seed ranges."""
    h = json.loads((ASSETS_DIR / "headline.json").read_text(encoding="utf-8"))
    assert h["test_n"] == 19200
    assert set(h["test_ate"].keys()) == {"conversion", "visit", "spend"}
    assert h["assumptions"] == {"margin": 0.5, "cost_per_contact": 0.05}
    assert h["base_case"]["target_all"]["test_profit_per_1000"] == pytest.approx(189.7, abs=0.05)
    assert h["base_case"]["s_learner"]["k_star_pct"] == 97
    assert h["base_case"]["s_learner"]["test_profit_per_1000"] == pytest.approx(215.0, abs=0.05)
    assert h["base_case"]["response_model"]["k_star_pct"] == 96
    assert h["base_case"]["response_model"]["test_profit_per_1000"] == pytest.approx(
        176.3, abs=0.05
    )
    assert set(h["seed_0_9_ate_ranges"].keys()) == {"conversion", "visit", "spend"}
    for target_stats in h["seed_0_9_ate_ranges"].values():
        assert target_stats["seeds"] == 10
        assert target_stats["min"] <= target_stats["mean"] <= target_stats["max"]
