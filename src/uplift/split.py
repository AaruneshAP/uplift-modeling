"""Stratified train/test split on the 3-level experimental arm."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SPLIT_SEED: int = 42
TEST_SIZE: float = 0.30
MAX_RATIO_GAP: float = 0.005  # 0.5 percentage points


def arm_ratios(df: pd.DataFrame) -> pd.Series:
    """Return the share of rows in each arm."""
    return df["arm"].value_counts(normalize=True).sort_index()


def split_train_test(
    df: pd.DataFrame, seed: int = SPLIT_SEED, test_size: float = TEST_SIZE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train/test, stratified on ``arm``, and assert the arm ratios agree.

    Args:
        df: Validated experiment frame with an ``arm`` column.
        seed: Random state for the split.
        test_size: Fraction of rows assigned to the test set.

    Returns:
        ``(train, test)`` frames that keep the original row index (row position in the CSV).

    Raises:
        AssertionError: If any arm ratio differs between train and test by more than
            0.5 percentage points.
    """
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=df["arm"])
    gap = (arm_ratios(train) - arm_ratios(test)).abs().max()
    assert gap <= MAX_RATIO_GAP, f"Arm ratio gap train vs test is {gap:.4%} (> 0.5 pp)"
    return train.sort_index(), test.sort_index()


def save_split(train: pd.DataFrame, test: pd.DataFrame, path: Path | str) -> Path:
    """Write the split membership (row index and split label) to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.concat(
        [
            pd.DataFrame({"row_index": train.index, "split": "train"}),
            pd.DataFrame({"row_index": test.index, "split": "test"}),
        ]
    ).sort_values("row_index")
    frame.to_csv(out, index=False)
    return out
