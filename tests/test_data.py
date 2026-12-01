"""Unit tests for Hillstrom data validation and derived columns."""

from __future__ import annotations

import pandas as pd
import pytest

from uplift.data import SEGMENT_LEVELS, validate_and_prepare


def _make_synthetic_frame() -> pd.DataFrame:
    """Create a valid 10-row synthetic Hillstrom-like DataFrame."""
    segments = [
        "Mens E-Mail",
        "Mens E-Mail",
        "Mens E-Mail",
        "Womens E-Mail",
        "Womens E-Mail",
        "Womens E-Mail",
        "No E-Mail",
        "No E-Mail",
        "No E-Mail",
        "No E-Mail",
    ]
    return pd.DataFrame(
        {
            "recency": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "history_segment": ["1) $0 - $100"] * 5 + ["2) $100 - $200"] * 5,
            "history": [29.99, 50.0, 75.5, 110.0, 120.5, 130.0, 45.0, 80.0, 150.0, 199.0],
            "mens": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            "womens": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "zip_code": ["Urban", "Rural", "Surburban"] * 3 + ["Urban"],
            "newbie": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            "channel": ["Web", "Phone", "Multichannel"] * 3 + ["Web"],
            "segment": segments,
            "visit": [1, 0, 0, 1, 0, 0, 0, 1, 0, 0],
            "conversion": [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            "spend": [0.0, 0.0, 0.0, 49.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )


def test_validate_and_prepare_synthetic_10_rows() -> None:
    """Synthetic 10-row frame passes validation and derives arm and treatment."""
    df = _make_synthetic_frame()
    prepared = validate_and_prepare(df, expected_rows=10)

    assert len(prepared) == 10
    assert list(prepared["arm"].cat.categories) == list(SEGMENT_LEVELS)
    expected_treatment = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    assert prepared["treatment"].tolist() == expected_treatment
    assert set(prepared["visit"].unique()).issubset({0, 1})
    assert set(prepared["conversion"].unique()).issubset({0, 1})


def test_validate_rejects_wrong_row_count() -> None:
    """Row count mismatch raises ValueError."""
    df = _make_synthetic_frame()
    with pytest.raises(ValueError, match="Expected 64000 rows"):
        validate_and_prepare(df, expected_rows=64_000)


def test_validate_rejects_non_binary_outcomes() -> None:
    """Non-0/1 values in visit or conversion raise ValueError."""
    df_bad_visit = _make_synthetic_frame()
    df_bad_visit.loc[0, "visit"] = 2
    with pytest.raises(ValueError, match="visit"):
        validate_and_prepare(df_bad_visit, expected_rows=10)

    df_bad_conv = _make_synthetic_frame()
    df_bad_conv.loc[0, "conversion"] = -1
    with pytest.raises(ValueError, match="conversion"):
        validate_and_prepare(df_bad_conv, expected_rows=10)


def test_validate_rejects_invalid_or_missing_segment_levels() -> None:
    """Unexpected or missing segment levels raise ValueError."""
    df_invalid = _make_synthetic_frame()
    df_invalid.loc[0, "segment"] = "Kids E-Mail"
    with pytest.raises(ValueError, match="Unexpected segment levels"):
        validate_and_prepare(df_invalid, expected_rows=10)

    df_missing_level = _make_synthetic_frame()
    df_missing_level["segment"] = "No E-Mail"
    with pytest.raises(ValueError, match="Missing expected segment levels"):
        validate_and_prepare(df_missing_level, expected_rows=10)
