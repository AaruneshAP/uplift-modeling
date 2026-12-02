"""Unit tests for Phase 6 drift input preparation and deterministic shift logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uplift.drift_inputs import build_drift_datasets, simulate_covariate_drift
from uplift.features import NUMERIC_FEATURES


def _make_sample_frame(n_rows: int = 300, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "recency": rng.integers(1, 13, size=n_rows),
            "history": rng.uniform(20.0, 300.0, size=n_rows),
            "mens": rng.integers(0, 2, size=n_rows),
            "womens": rng.integers(0, 2, size=n_rows),
            "newbie": rng.integers(0, 2, size=n_rows),
            "zip_code": rng.choice(["Rural", "Surburban", "Urban"], size=n_rows),
            "channel": rng.choice(["Phone", "Web", "Multichannel"], size=n_rows),
            "arm": np.tile(["Mens E-Mail", "Womens E-Mail", "No E-Mail"], n_rows // 3 + 1)[:n_rows],
        }
    )


def test_shift_leaves_unselected_columns_unchanged() -> None:
    """Simulated shift scales history and leaves mens, womens, newbie, zip_code intact."""
    df = _make_sample_frame(n_rows=300, seed=5)
    ref, cur = build_drift_datasets(df, seed=42)
    shifted = simulate_covariate_drift(cur, seed=42)

    assert np.allclose(shifted["history"], cur["history"] * 1.5)
    for col in ("mens", "womens", "newbie", "zip_code"):
        assert shifted[col].tolist() == cur[col].tolist()
    for col in [c for c in cur.columns if c.startswith("zip_code_")]:
        assert shifted[col].tolist() == cur[col].tolist()
    assert set(ref.columns) == set(cur.columns) == set(shifted.columns)
    assert all(c in shifted.columns for c in NUMERIC_FEATURES)


def test_shift_caps_recency_at_12() -> None:
    """Simulated shift adds 3 to recency and caps values at 12."""
    df = _make_sample_frame(n_rows=300, seed=7)
    _, cur = build_drift_datasets(df, seed=42)
    shifted = simulate_covariate_drift(cur, seed=42)

    assert (shifted["recency"] <= 12.0).all()
    expected_recency = np.minimum(cur["recency"] + 3.0, 12.0)
    assert shifted["recency"].tolist() == expected_recency.tolist()


def test_shift_is_deterministic_for_fixed_seed() -> None:
    """Repeated calls with the same seed produce bit-identical DataFrames."""
    df = _make_sample_frame(n_rows=300, seed=9)
    _, cur = build_drift_datasets(df, seed=42)

    s1 = simulate_covariate_drift(cur, seed=42)
    s2 = simulate_covariate_drift(cur, seed=42)
    pd.testing.assert_frame_equal(s1, s2)


def test_shift_changes_about_15pct_of_channel_labels() -> None:
    """About 15% of rows change channel label to Web and channel_Web dummy stays synced."""
    df = _make_sample_frame(n_rows=1000, seed=9)
    _, cur = build_drift_datasets(df, seed=42)
    shifted = simulate_covariate_drift(cur, seed=42)

    changed_frac = float((shifted["channel"] != cur["channel"]).mean())
    # Tolerance +-0.02 around 0.15 accommodates integer rounding for arbitrary sample sizes
    assert changed_frac == pytest.approx(0.15, abs=0.02)
    assert (shifted["channel_Web"] == (shifted["channel"] == "Web").astype(float)).all()
