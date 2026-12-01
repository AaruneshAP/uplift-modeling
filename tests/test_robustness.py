"""Unit tests for Phase 5a robustness checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uplift.checks import diff_in_proportions_ci
from uplift.data import SEGMENT_LEVELS, validate_and_prepare
from uplift.robustness import (
    compute_decile_uplift,
    evaluate_single_seed,
    filter_arm_subset,
    run_seed_stability,
)


def _make_synthetic_dataset(n_rows: int = 300, seed: int = 7) -> pd.DataFrame:
    """Create a balanced synthetic Hillstrom-formatted dataset."""
    rng = np.random.default_rng(seed)
    arms = np.tile(SEGMENT_LEVELS, n_rows // 3 + 1)[:n_rows]
    raw = pd.DataFrame(
        {
            "recency": rng.integers(1, 13, size=n_rows),
            "history_segment": ["1) $0 - $100"] * n_rows,
            "history": rng.uniform(20.0, 400.0, size=n_rows),
            "mens": rng.integers(0, 2, size=n_rows),
            "womens": rng.integers(0, 2, size=n_rows),
            "zip_code": rng.choice(["Urban", "Rural", "Surburban"], size=n_rows),
            "newbie": rng.integers(0, 2, size=n_rows),
            "channel": rng.choice(["Web", "Phone", "Multichannel"], size=n_rows),
            "segment": arms,
            "visit": rng.integers(0, 2, size=n_rows),
            "conversion": rng.binomial(1, 0.15, size=n_rows),
            "spend": rng.uniform(0.0, 50.0, size=n_rows),
        }
    )
    return validate_and_prepare(raw, expected_rows=n_rows)


def test_decile_binning_covers_every_row_with_near_equal_sizes() -> None:
    """10 bins have near-equal size, cover every row once, and order descending by score."""
    n = 103
    rng = np.random.default_rng(11)
    scores = rng.uniform(0.0, 1.0, size=n)
    t = rng.integers(0, 2, size=n)
    y = rng.integers(0, 2, size=n)

    dec_df = compute_decile_uplift(y, t, scores, n_bins=10)

    assert len(dec_df) == 10
    assert dec_df["decile"].tolist() == list(range(1, 11))
    assert int(dec_df["n"].sum()) == n
    assert (dec_df["n_treated"] + dec_df["n_control"]).tolist() == dec_df["n"].tolist()
    assert dec_df["n"].max() - dec_df["n"].min() <= 1
    # Decile 1 has highest scores, decile 10 lowest
    for idx in range(9):
        assert dec_df.loc[idx, "score_min"] >= dec_df.loc[idx + 1, "score_max"]


def test_decile_uplift_known_effect_matches_hand_calculation() -> None:
    """Synthetic frame with exact per-decile counts matches hand-calculated uplift and CI."""
    # 10 deciles x 10 rows each = 100 rows; decile 1 has highest scores (99..90)
    scores = np.arange(100, dtype=float)[::-1]
    t = np.tile([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], 10)
    y = np.zeros(100, dtype=int)
    # Decile 1 (rows 0..9): 4/5 treated positive (0.8), 1/5 control positive (0.2) -> uplift = 0.6
    y[0:4] = 1
    y[5] = 1
    # Decile 10 (rows 90..99): 1/5 treated positive (0.2), 2/5 control positive (0.4) -> -0.2
    y[90] = 1
    y[95:97] = 1

    dec_df = compute_decile_uplift(y, t, scores, n_bins=10, alpha=0.05)

    d1 = dec_df.loc[dec_df["decile"] == 1].iloc[0]
    exp_diff1, exp_lo1, exp_hi1 = diff_in_proportions_ci(4, 5, 1, 5, alpha=0.05)
    assert d1["treated_rate"] == pytest.approx(0.8)
    assert d1["control_rate"] == pytest.approx(0.2)
    assert d1["uplift"] == pytest.approx(0.6)
    assert d1["uplift"] == pytest.approx(exp_diff1)
    assert d1["ci_low"] == pytest.approx(exp_lo1)
    assert d1["ci_high"] == pytest.approx(exp_hi1)
    assert bool(d1["missing_group"]) is False

    d10 = dec_df.loc[dec_df["decile"] == 10].iloc[0]
    assert d10["treated_rate"] == pytest.approx(0.2)
    assert d10["control_rate"] == pytest.approx(0.4)
    assert d10["uplift"] == pytest.approx(-0.2)


def test_filter_arm_subset_mens_only_drops_womens() -> None:
    """Mens-only filtering excludes Womens E-Mail and preserves binary treatment."""
    df = _make_synthetic_dataset(n_rows=90, seed=3)
    mens_only = filter_arm_subset(df, "Mens E-Mail")

    arms_present = set(mens_only["arm"].astype(str).unique())
    assert arms_present == {"Mens E-Mail", "No E-Mail"}
    assert "Womens E-Mail" not in arms_present
    assert (mens_only.loc[mens_only["arm"] == "Mens E-Mail", "treatment"] == 1).all()
    assert (mens_only.loc[mens_only["arm"] == "No E-Mail", "treatment"] == 0).all()

    womens_only = filter_arm_subset(df, "Womens E-Mail")
    assert set(womens_only["arm"].astype(str).unique()) == {"Womens E-Mail", "No E-Mail"}
    assert "Mens E-Mail" not in set(womens_only["arm"].astype(str).unique())


def test_quick_3_seed_run_completes_and_returns_expected_keys() -> None:
    """A 3-seed stability run completes and returns expected summary tables and keys."""
    df = _make_synthetic_dataset(n_rows=300, seed=19)
    res = run_seed_stability(df, seeds=range(3))

    assert set(res.keys()) == {"per_seed_auuc", "per_seed_ate", "auuc_summary", "ate_summary"}
    assert set(res["per_seed_auuc"]["seed"].unique()) == {0, 1, 2}
    assert set(res["ate_summary"]["target"]) == {"conversion", "visit", "spend"}
    assert (res["ate_summary"]["n_seeds"] == 3).all()
    assert (res["auuc_summary"]["n_seeds"] == 3).all()
    assert set(res["auuc_summary"]["model"]) == {
        "Response model",
        "S-learner",
        "T-learner",
        "DR-learner",
    }

    ate_rows, auuc_rows = evaluate_single_seed(df, seed=42)
    assert len(ate_rows) == 3
    assert len(auuc_rows) == 8
    assert all(r["seed"] == 42 for r in ate_rows)
    assert all(r["seed"] == 42 for r in auuc_rows)
