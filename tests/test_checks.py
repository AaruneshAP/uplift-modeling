"""Unit tests for randomization, SMD balance, Wilson CI, and naive preview checks."""

from __future__ import annotations

import pandas as pd
import pytest
from statsmodels.stats.proportion import proportion_confint

from uplift.checks import (
    check_srm_counts,
    compute_arm_covariate_balance,
    compute_covariate_balance,
    compute_naive_effects,
    compute_smd,
    wilson_interval,
)


def test_compute_smd_known_shift() -> None:
    """SMD equals exact analytical value for a known shift between two groups."""
    treated = [10.0, 12.0, 14.0]  # mean=12, sample std=2
    control = [4.0, 6.0, 8.0]  # mean=6, sample std=2
    # pooled_sd = sqrt((4 + 4)/2) = 2 -> SMD = (12 - 6) / 2 = 3.0
    smd = compute_smd(treated, control)
    assert smd == pytest.approx(3.0, abs=1e-12)


def test_covariate_balance_flags_large_smd() -> None:
    """Synthetic DataFrame with known covariate shift flags |SMD| > 0.1."""
    df = pd.DataFrame(
        {
            "treatment": [1, 1, 1, 0, 0, 0],
            "recency": [10, 12, 14, 4, 6, 8],
            "history": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "mens": [1, 0, 1, 1, 0, 1],
            "womens": [0, 1, 0, 0, 1, 0],
            "newbie": [1, 0, 0, 1, 0, 0],
            "zip_code": ["Urban", "Rural", "Urban", "Urban", "Rural", "Urban"],
            "channel": ["Web", "Phone", "Web", "Web", "Phone", "Web"],
        }
    )
    balance = compute_covariate_balance(df, smd_threshold=0.1)
    recency_row = balance.loc[balance["feature"] == "recency"].iloc[0]
    history_row = balance.loc[balance["feature"] == "history"].iloc[0]

    assert recency_row["smd"] == pytest.approx(3.0, abs=1e-12)
    assert bool(recency_row["flagged"]) is True
    assert history_row["smd"] == pytest.approx(0.0, abs=1e-12)
    assert bool(history_row["flagged"]) is False


def test_wilson_interval_known_inputs() -> None:
    """Wilson interval matches statsmodels reference on known counts."""
    rate, low, high = wilson_interval(successes=150, n=1000, alpha=0.05)
    ref_low, ref_high = proportion_confint(count=150, nobs=1000, alpha=0.05, method="wilson")

    assert rate == pytest.approx(0.15, abs=1e-12)
    assert low == pytest.approx(ref_low, abs=1e-12)
    assert high == pytest.approx(ref_high, abs=1e-12)
    assert 0.0 <= low < rate < high <= 1.0

    zero_rate, zero_low, zero_high = wilson_interval(successes=0, n=100, alpha=0.05)
    assert zero_rate == 0.0
    assert zero_low == 0.0
    assert zero_high > 0.0


def test_srm_perfectly_balanced_gives_p_one() -> None:
    """Chi-square SRM test on perfectly balanced counts returns p = 1.0."""
    res = check_srm_counts({"Mens E-Mail": 100, "Womens E-Mail": 100, "No E-Mail": 100}, alpha=0.05)
    assert res.expected == pytest.approx(100.0)
    assert res.statistic == pytest.approx(0.0, abs=1e-12)
    assert res.p_value == pytest.approx(1.0, abs=1e-12)
    assert res.passed is True


def test_srm_imbalanced_fails() -> None:
    """Chi-square SRM test detects severe sample ratio imbalance."""
    res = check_srm_counts({"Mens E-Mail": 200, "Womens E-Mail": 50, "No E-Mail": 50}, alpha=0.05)
    assert res.p_value < 0.05
    assert res.passed is False


def test_naive_effects_known_rates() -> None:
    """Naive effect preview computes exact rate difference between email arm and control."""
    df = pd.DataFrame(
        {
            "arm": ["Mens E-Mail"] * 10 + ["Womens E-Mail"] * 10 + ["No E-Mail"] * 10,
            "visit": [1] * 3 + [0] * 7 + [1] * 2 + [0] * 8 + [1] * 1 + [0] * 9,
            "conversion": [1] + [0] * 9 + [0] * 10 + [0] * 10,
        }
    )
    naive = compute_naive_effects(df, alpha=0.05)
    mens_visit = naive.loc[(naive["outcome"] == "visit") & (naive["arm"] == "Mens E-Mail")].iloc[0]
    assert mens_visit["rate_treated"] == pytest.approx(0.3)
    assert mens_visit["rate_control"] == pytest.approx(0.1)
    assert mens_visit["diff"] == pytest.approx(0.2)
    assert mens_visit["ci_low"] < mens_visit["diff"] < mens_visit["ci_high"]


def test_arm_covariate_balance_pairwise_comparisons() -> None:
    """Per-arm balance computes SMDs for all three pairwise arm comparisons."""
    df = pd.DataFrame(
        {
            "arm": ["Mens E-Mail"] * 3 + ["Womens E-Mail"] * 3 + ["No E-Mail"] * 3,
            "recency": [10, 12, 14, 4, 6, 8, 4, 6, 8],
            "history": [100.0] * 9,
            "mens": [1, 0, 1] * 3,
            "womens": [0, 1, 0] * 3,
            "newbie": [1, 0, 0] * 3,
            "zip_code": ["Urban", "Rural", "Urban"] * 3,
            "channel": ["Web", "Phone", "Web"] * 3,
        }
    )
    arm_balance = compute_arm_covariate_balance(df, smd_threshold=0.1)
    assert set(arm_balance["comparison"].unique()) == {
        "Mens E-Mail vs No E-Mail",
        "Womens E-Mail vs No E-Mail",
        "Mens E-Mail vs Womens E-Mail",
    }
    mens_vs_ctrl = arm_balance.loc[
        (arm_balance["comparison"] == "Mens E-Mail vs No E-Mail")
        & (arm_balance["feature"] == "recency")
    ].iloc[0]
    womens_vs_ctrl = arm_balance.loc[
        (arm_balance["comparison"] == "Womens E-Mail vs No E-Mail")
        & (arm_balance["feature"] == "recency")
    ].iloc[0]
    assert mens_vs_ctrl["smd"] == pytest.approx(3.0, abs=1e-12)
    assert bool(mens_vs_ctrl["flagged"]) is True
    assert womens_vs_ctrl["smd"] == pytest.approx(0.0, abs=1e-12)
    assert bool(womens_vs_ctrl["flagged"]) is False
