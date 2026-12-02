"""Pure helpers to build Phase 6 drift reference/current tables and simulated shifts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from uplift.features import build_feature_matrix
from uplift.split import SPLIT_SEED, TEST_SIZE, split_train_test

RAW_DRIFT_CAT_COLS: tuple[str, ...] = ("zip_code", "channel")


def build_drift_frame(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build Phase 2 feature matrix plus raw string ``zip_code`` and ``channel`` columns."""
    matrix = build_feature_matrix(df, columns=feature_columns)
    cols = list(matrix.columns)
    raw_cats = df.loc[:, list(RAW_DRIFT_CAT_COLS)].astype(str)
    combined = pd.concat([matrix, raw_cats], axis=1)
    return combined, cols


def build_drift_datasets(
    df: pd.DataFrame,
    seed: int = SPLIT_SEED,
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(reference_df, current_test_df)`` from the stratified Phase 2 split."""
    train, test = split_train_test(df, seed=seed, test_size=test_size)
    reference_df, feature_cols = build_drift_frame(train)
    current_test_df, _ = build_drift_frame(test, feature_columns=feature_cols)
    return reference_df.reset_index(drop=True), current_test_df.reset_index(drop=True)


def simulate_covariate_drift(
    current_df: pd.DataFrame,
    seed: int = 42,
    relabelling_fraction: float = 0.15,
) -> pd.DataFrame:
    """Apply a deterministic simulated shift to test covariates for drift monitor verification.

    Applies:
      - ``recency``: ``min(recency + 3, 12)``
      - ``history``: ``history * 1.5``
      - ``channel``: randomly relabels ``relabelling_fraction`` (default 15%) of non-Web
        rows (or as many non-Web rows as exist) to ``"Web"`` and syncs ``channel_*`` dummies.

    Leaves ``mens``, ``womens``, ``newbie``, ``zip_code``, and ``zip_code_*`` unchanged.
    """
    shifted = current_df.copy()
    shifted["recency"] = np.minimum(shifted["recency"].to_numpy(dtype=float) + 3.0, 12.0)
    shifted["history"] = shifted["history"].to_numpy(dtype=float) * 1.5

    rng = np.random.default_rng(seed)
    channels = shifted["channel"].astype(str).to_numpy()
    non_web_idx = np.flatnonzero(channels != "Web")
    n_to_change = min(len(non_web_idx), round(relabelling_fraction * len(shifted)))
    if n_to_change > 0:
        chosen = rng.choice(non_web_idx, size=n_to_change, replace=False)
        channels = channels.copy()
        channels[chosen] = "Web"
        shifted["channel"] = channels

    # Keep one-hot channel_* columns consistent with the relabelled channel column
    channel_cols = [c for c in shifted.columns if c.startswith("channel_")]
    if channel_cols:
        rebuilt = build_feature_matrix(
            shifted,
            columns=[c for c in shifted.columns if c not in RAW_DRIFT_CAT_COLS],
        )
        for col in channel_cols:
            shifted[col] = rebuilt[col].to_numpy()

    return shifted
