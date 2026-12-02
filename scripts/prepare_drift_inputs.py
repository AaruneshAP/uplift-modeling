"""Prepare gitignored reference, test, and simulated-shift CSVs for Evidently."""

from __future__ import annotations

import argparse
from pathlib import Path

from uplift.config import load_config
from uplift.data import load_hillstrom
from uplift.drift_inputs import build_drift_datasets, simulate_covariate_drift


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Prepare Phase 6 drift input CSVs.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/drift"))
    return parser.parse_args()


def main() -> None:
    """Write reference.csv, current_test.csv, and current_shifted.csv."""
    args = parse_args()
    config = load_config(args.config)
    df = load_hillstrom(config.raw_data_path, verbose=False)

    reference_df, current_test_df = build_drift_datasets(df)
    current_shifted_df = simulate_covariate_drift(current_test_df, seed=42)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = args.out_dir / "reference.csv"
    test_path = args.out_dir / "current_test.csv"
    shift_path = args.out_dir / "current_shifted.csv"

    reference_df.to_csv(ref_path, index=False)
    current_test_df.to_csv(test_path, index=False)
    current_shifted_df.to_csv(shift_path, index=False)

    changed_frac = float((current_shifted_df["channel"] != current_test_df["channel"]).mean())
    print(f"Wrote {ref_path} ({len(reference_df)} rows)")
    print(f"Wrote {test_path} ({len(current_test_df)} rows)")
    print(
        f"Wrote {shift_path} ({len(current_shifted_df)} rows, "
        f"channel changed fraction={changed_frac:.4f})"
    )


if __name__ == "__main__":
    main()
