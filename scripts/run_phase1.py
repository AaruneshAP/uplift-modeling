"""Entry point for Phase 1: data validation, randomization checks, and reporting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from uplift.checks import (
    check_srm,
    compute_arm_covariate_balance,
    compute_covariate_balance,
    compute_naive_effects,
    compute_outcome_rates,
    verify_sanity_ranges,
)
from uplift.config import load_config
from uplift.data import download_hillstrom, load_hillstrom
from uplift.report import write_phase1_reports


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for Phase 1 execution."""
    parser = argparse.ArgumentParser(description="Run Phase 1 Hillstrom randomization diagnostics.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/phase1.yaml"),
        help="Path to Phase 1 YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the full Phase 1 validation, check, and reporting pipeline."""
    args = parse_args()
    config = load_config(args.config)
    np.random.seed(config.seed)

    source = download_hillstrom(config.raw_data_path)
    print(f"Data source: {source}")

    df = load_hillstrom(config.raw_data_path, verbose=True)
    sanity_rates = verify_sanity_ranges(df)
    print(
        f"Sanity check passed: visit_rate={sanity_rates['visit_rate']:.6f}, "
        f"conversion_rate={sanity_rates['conversion_rate']:.6f}"
    )

    srm_result = check_srm(df, alpha=config.alpha)
    print(
        f"SRM check: stat={srm_result.statistic:.4f}, "
        f"p_value={srm_result.p_value:.6f}, passed={srm_result.passed}"
    )

    balance_df = compute_covariate_balance(df, smd_threshold=config.smd_threshold)
    print("\nCovariate Balance (Any E-Mail vs No E-Mail):")
    print(balance_df.to_string(index=False))

    arm_balance_df = compute_arm_covariate_balance(df, smd_threshold=config.smd_threshold)
    print("\nPer-Arm Pairwise Covariate Balance:")
    print(arm_balance_df.to_string(index=False))

    rates_df = compute_outcome_rates(df, alpha=config.alpha)
    print("\nOutcome Rates per Arm (95% Wilson CI):")
    print(rates_df.to_string(index=False))

    naive_df = compute_naive_effects(df, alpha=config.alpha)
    print("\nNaive Effect Preview vs No E-Mail (Preview Only - Not a Model):")
    print(naive_df.to_string(index=False))

    artifacts = write_phase1_reports(
        config=config,
        n_rows=len(df),
        data_source=source,
        sanity_rates=sanity_rates,
        srm_result=srm_result,
        balance_df=balance_df,
        arm_balance_df=arm_balance_df,
        rates_df=rates_df,
        naive_df=naive_df,
    )
    print("\nGenerated Phase 1 artifacts:")
    for name, path in artifacts.items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()
