"""Dataset download, loading, dtype enforcement, and validation for Hillstrom."""

from __future__ import annotations

import shutil
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

EXPECTED_ROWS: int = 64_000
FALLBACK_URL: str = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
SEGMENT_LEVELS: tuple[str, ...] = ("Mens E-Mail", "Womens E-Mail", "No E-Mail")

RAW_DTYPES: dict[str, str] = {
    "recency": "int64",
    "history_segment": "string",
    "history": "float64",
    "mens": "int64",
    "womens": "int64",
    "zip_code": "string",
    "newbie": "int64",
    "channel": "string",
    "segment": "string",
    "visit": "int64",
    "conversion": "int64",
    "spend": "float64",
}

REQUIRED_COLUMNS: tuple[str, ...] = tuple(RAW_DTYPES.keys())
BINARY_COLUMNS: tuple[str, ...] = ("visit", "conversion", "mens", "womens", "newbie")


def download_hillstrom(dest_path: Path | str) -> str:
    """Download the Hillstrom dataset to ``dest_path`` if it does not already exist.

    Tries ``sklift.datasets.fetch_hillstrom`` first, then falls back to the direct
    MineThatData CSV URL. Records the provenance in a sibling ``.source`` file so
    subsequent pipeline steps report how the file was acquired.

    Args:
        dest_path: Target path for the raw CSV file.

    Returns:
        Description of the data source used.
    """
    target = Path(dest_path)
    source_marker = target.with_suffix(".source")

    if target.exists() and target.stat().st_size > 0:
        if source_marker.exists():
            recorded = source_marker.read_text(encoding="utf-8").strip()
            if recorded:
                return recorded
        return f"existing ({target.as_posix()})"

    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        from sklift.datasets import fetch_hillstrom

        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle = fetch_hillstrom(
                target_col="all",
                data_home=tmp_dir,
                dest_subdir="hillstrom",
                download_if_missing=True,
                return_X_y_t=False,
            )
            combined = pd.concat([bundle.data, bundle.treatment, bundle.target], axis=1)
            combined = combined[list(REQUIRED_COLUMNS)]
            tmp_csv = target.with_suffix(".tmp.csv")
            combined.to_csv(tmp_csv, index=False)
            shutil.move(str(tmp_csv), str(target))
        source = "scikit-uplift (fetch_hillstrom)"
        source_marker.write_text(source, encoding="utf-8")
        return source
    except Exception as exc:
        print(f"scikit-uplift fetch_hillstrom failed ({exc}); falling back to direct URL...")

    tmp_csv = target.with_suffix(".tmp.csv")
    urllib.request.urlretrieve(FALLBACK_URL, tmp_csv)  # noqa: S310
    shutil.move(str(tmp_csv), str(target))
    source = f"direct URL ({FALLBACK_URL})"
    source_marker.write_text(source, encoding="utf-8")
    return source


def validate_and_prepare(
    df: pd.DataFrame,
    expected_rows: int | None = EXPECTED_ROWS,
) -> pd.DataFrame:
    """Validate schema, dtypes, segment levels, and binary targets; derive arm and treatment.

    Args:
        df: Raw Hillstrom-formatted DataFrame.
        expected_rows: Exact row count required, or ``None`` to skip the row-count check.

    Returns:
        Validated copy of ``df`` with explicit dtypes and derived ``arm`` and
        ``treatment`` columns.

    Raises:
        ValueError: If any schema, row-count, level, or value constraint is violated.
    """
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")

    prepared = df.loc[:, list(REQUIRED_COLUMNS)].copy()

    if prepared.isna().any().any():
        null_counts = prepared.isna().sum()
        bad_cols = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Unexpected missing values in columns: {bad_cols}")

    for col, dtype in RAW_DTYPES.items():
        prepared[col] = prepared[col].astype(dtype)

    observed_segments = set(prepared["segment"].astype(str).unique())
    expected_segments = set(SEGMENT_LEVELS)
    invalid_segments = observed_segments - expected_segments
    if invalid_segments:
        raise ValueError(f"Unexpected segment levels: {sorted(invalid_segments)}")
    if observed_segments != expected_segments:
        missing_segments = sorted(expected_segments - observed_segments)
        raise ValueError(f"Missing expected segment levels: {missing_segments}")

    for col in BINARY_COLUMNS:
        unique_vals = set(prepared[col].unique().tolist())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"Column '{col}' must contain only 0/1, got {sorted(unique_vals)}")

    prepared["arm"] = pd.Categorical(
        prepared["segment"].astype(str),
        categories=list(SEGMENT_LEVELS),
        ordered=False,
    )
    prepared["treatment"] = (prepared["segment"].astype(str) != "No E-Mail").astype("int64")
    return prepared


def print_dataset_summary(df: pd.DataFrame) -> None:
    """Print observed dataset dimensions, dtypes, arm/treatment counts, and binary checks."""
    print(f"Loaded dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Column dtypes:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col}: {dtype}")
    print("Arm counts (3 levels):")
    for arm in SEGMENT_LEVELS:
        count = int((df["arm"] == arm).sum())
        print(f"  - {arm}: {count}")
    print("Treatment counts (1=any email, 0=No E-Mail):")
    for val in (0, 1):
        count = int((df["treatment"] == val).sum())
        print(f"  - treatment={val}: {count}")
    for col in ("visit", "conversion"):
        vals = sorted(int(v) for v in df[col].unique())
        rate = float(df[col].mean())
        print(f"{col}: unique={vals}, rate={rate:.6f}")


def load_hillstrom(
    csv_path: Path | str,
    expected_rows: int | None = EXPECTED_ROWS,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load and validate the Hillstrom CSV with explicit dtypes.

    Args:
        csv_path: Path to the local CSV file.
        expected_rows: Exact row count required (default 64,000).
        verbose: Whether to print observed schema and summary counts.

    Returns:
        Validated DataFrame ready for randomization checks.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")

    raw_df = pd.read_csv(path, dtype=RAW_DTYPES)
    prepared = validate_and_prepare(raw_df, expected_rows=expected_rows)
    if verbose:
        print_dataset_summary(prepared)
    return prepared


def main() -> None:
    """CLI helper to download the Hillstrom CSV if missing and report the source."""
    import sys

    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/hillstrom.csv")
    source = download_hillstrom(dest)
    print(f"Hillstrom data ready at {dest} (source: {source})")


if __name__ == "__main__":
    main()
