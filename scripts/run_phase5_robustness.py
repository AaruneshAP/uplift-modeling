"""Entry point for Phase 5a: seed stability, per-arm analysis, and decile uplift."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uplift.bootstrap import BOOT_SEED, N_BOOT
from uplift.config import load_config
from uplift.data import load_hillstrom
from uplift.robustness import (
    ATE_TARGETS,
    OUTCOME_TARGETS,
    SEED_MODELS,
    compute_ate,
    compute_decile_uplift,
    evaluate_single_seed,
    fit_and_score_model,
    run_arm_analysis,
    run_seed_stability,
)
from uplift.split import SPLIT_SEED, split_train_test

DECILE_MODELS: tuple[str, ...] = ("S-learner", "Response model")
MARGIN_ASSUMPTION: float = 0.5
COST_LEVELS_ASSUMPTION: tuple[float, ...] = (0.05, 0.25)

# source: reports/phase3/summary.md
PHASE3_SEED42_AUUC: dict[str, dict[str, float]] = {
    "conversion": {
        "Response model": 0.00014,
        "S-learner": 0.00001,
        "T-learner": 0.00002,
        "DR-learner": 0.00042,
    },
    "visit": {
        "Response model": 0.00393,
        "S-learner": 0.00339,
        "T-learner": 0.00236,
        "DR-learner": 0.00194,
    },
}
PHASE3_AUUC_TOL: float = 6e-6

PLOT_STYLE: dict[str, object] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Phase 5a robustness checks (seed stability, per-arm, decile uplift)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase5"))
    parser.add_argument("--seeds", type=int, default=10, help="Number of split seeds (0..seeds-1).")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a quick 3-seed check (overrides --seeds to 3).",
    )
    return parser.parse_args()


def assert_seed42_matches_phase3(seed42_auucs: pd.DataFrame) -> float:
    """Assert seed-42 AUUCs reproduce Phase 3 summary values within 6e-6."""
    max_diff = 0.0
    for target, expected_by_model in PHASE3_SEED42_AUUC.items():
        for model_name, expected in expected_by_model.items():
            actual = float(
                seed42_auucs.loc[
                    (seed42_auucs["target"] == target) & (seed42_auucs["model"] == model_name),
                    "auuc",
                ].iloc[0]
            )
            diff = abs(actual - expected)
            max_diff = max(max_diff, diff)
            assert diff <= PHASE3_AUUC_TOL, (
                f"Seed 42 AUUC mismatch for ({target}, {model_name}): "
                f"actual={actual:.6f}, expected={expected:.5f}, diff={diff:.2e} > {PHASE3_AUUC_TOL}"
            )
    return max_diff


def plot_seed_stability(
    per_seed_auuc: pd.DataFrame,
    auuc_summary: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot per-seed AUUC points plus mean per model for conversion and visit."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_colors = {
        "Response model": "#888888",
        "S-learner": "#4c78a8",
        "T-learner": "#f58518",
        "DR-learner": "#b279a2",
    }

    with plt.style.context("default"), plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
        for ax, target in zip(axes, OUTCOME_TARGETS, strict=True):
            sub_pts = per_seed_auuc.loc[per_seed_auuc["target"] == target]
            sub_sum = auuc_summary.loc[auuc_summary["target"] == target]
            ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2, label="Zero line (0)")

            x_positions = np.arange(len(SEED_MODELS))
            for idx, model_name in enumerate(SEED_MODELS):
                m_pts = sub_pts.loc[sub_pts["model"] == model_name].sort_values("seed")
                vals = m_pts["auuc"].to_numpy(dtype=float)
                offsets = np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else np.array([0.0])
                color = model_colors[model_name]
                ax.scatter(
                    np.full(len(vals), idx, dtype=float) + offsets,
                    vals,
                    color=color,
                    alpha=0.72,
                    s=38,
                    zorder=3,
                    label="Per-seed AUUC" if idx == 1 else None,
                )
                mean_val = float(sub_sum.loc[sub_sum["model"] == model_name, "mean"].iloc[0])
                ax.scatter(
                    [idx],
                    [mean_val],
                    color="#d62728",
                    marker="D",
                    s=64,
                    edgecolor="black",
                    linewidth=0.7,
                    zorder=4,
                    label="Mean AUUC" if idx == 0 else None,
                )

            ax.set_xticks(x_positions)
            ax.set_xticklabels(SEED_MODELS, rotation=12, ha="right")
            ax.set_xlabel("Model")
            ax.set_ylabel("Test AUUC (vs random, per row)")
            ax.set_title(f"Seed stability: {target} ({len(sub_pts['seed'].unique())} splits)")
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend(loc="best")

        fig.suptitle("Phase 5a Seed Stability Across 70/30 Arm-Stratified Splits", fontsize=13)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    return out_path


def plot_decile_uplift(
    decile_tables: dict[tuple[str, str], pd.DataFrame],
    ates: dict[str, float],
    out_path: Path,
) -> Path:
    """Plot a 2 x 2 grid (S-learner, Response model x conversion, visit) of decile uplift."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.style.context("default"), plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True)
        for row_idx, model_name in enumerate(DECILE_MODELS):
            for col_idx, target in enumerate(OUTCOME_TARGETS):
                ax = axes[row_idx, col_idx]
                df_dec = decile_tables[(model_name, target)]
                deciles = df_dec["decile"].to_numpy(dtype=int)
                uplift = df_dec["uplift"].to_numpy(dtype=float)
                yerr_lo = uplift - df_dec["ci_low"].to_numpy(dtype=float)
                yerr_hi = df_dec["ci_high"].to_numpy(dtype=float) - uplift

                valid = ~np.isnan(uplift)
                ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0, label="Zero uplift")
                ax.axhline(
                    ates[target],
                    color="#d62728",
                    linestyle="--",
                    linewidth=1.3,
                    label=f"Test ATE ({ates[target]:.5f})",
                )
                ax.errorbar(
                    deciles[valid],
                    uplift[valid],
                    yerr=[yerr_lo[valid], yerr_hi[valid]],
                    fmt="o-",
                    color="#4c78a8" if model_name == "S-learner" else "#666666",
                    capsize=3.5,
                    linewidth=1.5,
                    markersize=5,
                    label="Decile uplift (95% Wald CI)",
                )

                missing_deciles = df_dec.loc[df_dec["missing_group"], "decile"].tolist()
                if missing_deciles:
                    ax.text(
                        0.03,
                        0.05,
                        f"Missing treated/control in deciles: {missing_deciles}",
                        transform=ax.transAxes,
                        fontsize=8.5,
                        color="#b22222",
                        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff3f3", "alpha": 0.9},
                    )

                ax.set_xticks(deciles)
                ax.set_title(f"{model_name} — {target}")
                if row_idx == 1:
                    ax.set_xlabel("Score decile (1 = highest predicted score)")
                if col_idx == 0:
                    ax.set_ylabel("Uplift (treated - control rate)")
                ax.grid(alpha=0.35, linestyle=":")
                ax.legend(loc="best", fontsize=8.5)

        fig.suptitle(
            "Decile Uplift on Test Set (Seed 42 Split, 95% Wald CI for Difference in Proportions)",
            fontsize=13,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    return out_path


def _fmt_float(val: float, digits: int = 5) -> str:
    if pd.isna(val):
        return "nan"
    return f"{val:.{digits}f}"


def _range_status(val: float, lo: float, hi: float) -> str:
    if val < lo:
        return "below range"
    if val > hi:
        return "above range"
    return "within range"


def _format_per_seed_row(
    seed_label: str,
    target: str,
    ate_val: float,
    auuc_by_model: pd.Series,
) -> str:
    vals = " | ".join(f"{float(auuc_by_model[m]):.5f}" for m in SEED_MODELS)
    return f"| {seed_label} | {target} | {ate_val:.5f} | {vals} |"


def build_robustness_markdown(
    n_seeds: int,
    seed_results: dict[str, pd.DataFrame],
    seed42_ates: pd.DataFrame,
    seed42_auucs: pd.DataFrame,
    arm_df: pd.DataFrame,
    decile_tables: dict[tuple[str, str], pd.DataFrame],
    ates_seed42: dict[str, float],
) -> str:
    """Build reports/phase5/robustness.md strictly from computed results."""
    ate_sum = seed_results["ate_summary"]
    auuc_sum = seed_results["auuc_summary"]
    per_seed_auuc = seed_results["per_seed_auuc"]
    per_seed_ate = seed_results["per_seed_ate"]

    lines: list[str] = [
        "# Phase 5a Robustness Analysis",
        "",
        "Intent-to-treat evaluation on the static Hillstrom email dataset (64,000 rows).",
        "",
        "## Part 1: Split-Seed Stability",
        "",
        (
            f"Repeated 70/30 arm-stratified splits for seeds `0..{n_seeds - 1}` "
            f"(`{n_seeds}` seeds). Models use fixed Phase 3 hyperparameters without tuning or "
            "within-seed bootstrap. Seed `42` (`reference (Phase 2-4 split)`) is shown in the "
            "per-seed table for comparison and excluded from all `0..9` summary statistics."
        ),
        "",
        "### Test ATE Across Seeds",
        "",
        "| Target | Seeds | Mean | SD | Min | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for _, row in ate_sum.iterrows():
        digits = 4 if row["target"] == "spend" else 5
        lines.append(
            f"| {row['target']} | {int(row['n_seeds'])} | "
            f"{row['mean']:.{digits}f} | {row['sd']:.{digits}f} | "
            f"{row['min']:.{digits}f} | {row['max']:.{digits}f} |"
        )

    lines.extend(
        [
            "",
            "### Test AUUC Across Seeds",
            "",
            "| Target | Model | Seeds | Mean | SD | Min | Max | AUUC > 0 | AUUC > Response |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for _, row in auuc_sum.iterrows():
        gt_resp = (
            "—"
            if row["n_gt_response"] is None or pd.isna(row["n_gt_response"])
            else f"{int(row['n_gt_response'])} / {int(row['n_seeds'])}"
        )
        lines.append(
            f"| {row['target']} | {row['model']} | {int(row['n_seeds'])} | "
            f"{row['mean']:.5f} | {row['sd']:.5f} | {row['min']:.5f} | {row['max']:.5f} | "
            f"{int(row['n_gt_zero'])} / {int(row['n_seeds'])} | {gt_resp} |"
        )

    lines.extend(
        [
            "",
            "<details>",
            f"<summary>Per-seed AUUC and ATE values (seeds 0..{n_seeds - 1}, "
            "plus seed 42 reference)</summary>",
            "",
            "| Seed | Target | ATE | Response AUUC | S-learner AUUC | "
            "T-learner AUUC | DR-learner AUUC |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for seed in sorted(per_seed_auuc["seed"].unique()):
        for target in OUTCOME_TARGETS:
            ate_val = float(
                per_seed_ate.loc[
                    (per_seed_ate["seed"] == seed) & (per_seed_ate["target"] == target), "ate"
                ].iloc[0]
            )
            sub = per_seed_auuc.loc[
                (per_seed_auuc["seed"] == seed) & (per_seed_auuc["target"] == target)
            ].set_index("model")["auuc"]
            lines.append(_format_per_seed_row(str(int(seed)), target, ate_val, sub))

    for target in OUTCOME_TARGETS:
        ate42_val = float(seed42_ates.loc[seed42_ates["target"] == target, "ate"].iloc[0])
        sub42 = seed42_auucs.loc[seed42_auucs["target"] == target].set_index("model")["auuc"]
        lines.append(
            _format_per_seed_row("42 (reference (Phase 2-4 split))", target, ate42_val, sub42)
        )

    lines.extend(
        [
            "",
            "</details>",
            "",
            "![Seed stability AUUC](seed_stability.png)",
            "",
            "## Part 2: Each Email Arm Separately (Seed 42 Split)",
            "",
            (
                f"Fixed Phase 2 split (`seed={SPLIT_SEED}`), keeping only the named email arm "
                f"and `No E-Mail` (dropping the other email arm). Bootstrap uses `{N_BOOT}` "
                f"arm-stratified resamples of the test subset with `seed={BOOT_SEED}` and fixed "
                "model scores."
            ),
            "",
            "| Treated Arm | Target | Model | Train N | Test N | AUUC [95% CI] | "
            "Test ATE [95% CI] |",
            "| --- | --- | --- | ---: | ---: | --- | --- |",
        ]
    )

    for _, row in arm_df.iterrows():
        lines.append(
            f"| {row['arm']} | {row['target']} | {row['model']} | "
            f"{int(row['n_train']):,} | {int(row['n_test']):,} | "
            f"{row['auuc']:.5f} [{row['auuc_ci_low']:.5f}, {row['auuc_ci_high']:.5f}] | "
            f"{row['ate']:.5f} [{row['ate_ci_low']:.5f}, {row['ate_ci_high']:.5f}] |"
        )

    lines.extend(
        [
            "",
            "## Part 3: Decile Uplift Analysis (Seed 42 Split)",
            "",
            (
                "Test rows (`n = 19,200`) are ranked descending by predicted score and split "
                "into 10 equal-size bins (decile 1 = highest score, decile 10 = lowest score). "
                "Confidence intervals are 95% Wald intervals for the difference of two independent "
                "proportions."
            ),
            "",
            "![Decile uplift plots](decile_uplift.png)",
            "",
        ]
    )

    for model_name in DECILE_MODELS:
        for target in OUTCOME_TARGETS:
            df_dec = decile_tables[(model_name, target)]
            missing_dec = df_dec.loc[df_dec["missing_group"], "decile"].tolist()
            note = (
                f"Missing treated/control rows in deciles: {missing_dec}."
                if missing_dec
                else "All 10 deciles contain both treated and control rows."
            )
            lines.extend(
                [
                    f"### {model_name} — {target} (Test ATE = {ates_seed42[target]:.5f})",
                    "",
                    note,
                    "",
                    "| Decile | N | Treated | Control | Treated Rate | Control Rate | "
                    "Uplift | 95% Wald CI |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
                ]
            )
            for _, row in df_dec.iterrows():
                ci_str = (
                    "nan"
                    if pd.isna(row["ci_low"])
                    else f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]"
                )
                lines.append(
                    f"| {int(row['decile'])} | {int(row['n']):,} | "
                    f"{int(row['n_treated']):,} | {int(row['n_control']):,} | "
                    f"{_fmt_float(row['treated_rate'])} | {_fmt_float(row['control_rate'])} | "
                    f"{_fmt_float(row['uplift'])} | {ci_str} |"
                )
            lines.append("")

    conv_ate = ate_sum.loc[ate_sum["target"] == "conversion"].iloc[0]
    visit_ate = ate_sum.loc[ate_sum["target"] == "visit"].iloc[0]
    spend_ate = ate_sum.loc[ate_sum["target"] == "spend"].iloc[0]

    # Seed 42 vs seeds 0..9 ranges
    ate_comp_parts = []
    for target, sum_row, digits in (
        ("conversion", conv_ate, 5),
        ("visit", visit_ate, 5),
        ("spend", spend_ate, 4),
    ):
        val42 = float(seed42_ates.loc[seed42_ates["target"] == target, "ate"].iloc[0])
        status = _range_status(val42, float(sum_row["min"]), float(sum_row["max"]))
        ate_comp_parts.append(
            f"{target} `{val42:.{digits}f}` ({status} vs `[{sum_row['min']:.{digits}f}, "
            f"{sum_row['max']:.{digits}f}]`)"
        )

    auuc_comp_parts = []
    for target in OUTCOME_TARGETS:
        sub_sum = auuc_sum.loc[auuc_sum["target"] == target]
        sub42 = seed42_auucs.loc[seed42_auucs["target"] == target].set_index("model")["auuc"]
        model_strs = []
        for _, row in sub_sum.iterrows():
            m = str(row["model"])
            v42 = float(sub42[m])
            status = _range_status(v42, float(row["min"]), float(row["max"]))
            model_strs.append(
                f"`{m}` `{v42:.5f}` ({status} vs `[{row['min']:.5f}, {row['max']:.5f}]`)"
            )
        auuc_comp_parts.append(f"{target}: " + ", ".join(model_strs))

    # Max response-beating counts per target
    conv_max_wins = int(
        auuc_sum.loc[auuc_sum["target"] == "conversion", "n_gt_response"].dropna().max()
    )
    visit_max_wins = int(
        auuc_sum.loc[auuc_sum["target"] == "visit", "n_gt_response"].dropna().max()
    )

    # Spend break-even cost across seeds
    spend_vals = per_seed_ate.loc[per_seed_ate["target"] == "spend", "ate"].to_numpy(dtype=float)
    breakeven = MARGIN_ASSUMPTION * spend_vals
    prof_005 = int((breakeven > COST_LEVELS_ASSUMPTION[0]).sum())
    prof_025 = int((breakeven > COST_LEVELS_ASSUMPTION[1]).sum())

    # Arm ATEs vs pooled ATE
    arm_summary_parts = []
    for target in OUTCOME_TARGETS:
        sub_arm = arm_df.loc[arm_df["target"] == target].drop_duplicates(subset=["arm"])
        mens_row = sub_arm.loc[sub_arm["arm"] == "Mens E-Mail"].iloc[0]
        womens_row = sub_arm.loc[sub_arm["arm"] == "Womens E-Mail"].iloc[0]
        mean_arm_ate = 0.5 * (float(mens_row["ate"]) + float(womens_row["ate"]))
        mens_excl = not (float(mens_row["ate_ci_low"]) <= 0.0 <= float(mens_row["ate_ci_high"]))
        womens_excl = not (
            float(womens_row["ate_ci_low"]) <= 0.0 <= float(womens_row["ate_ci_high"])
        )
        arm_summary_parts.append(
            f"{target}: pooled ATE `{ates_seed42[target]:.5f}` vs mean of arm ATEs "
            f"`{mean_arm_ate:.5f}` (`Mens E-Mail` `{mens_row['ate']:.5f}`, CI "
            f"`[{'excludes' if mens_excl else 'includes'} 0]`: "
            f"`[{mens_row['ate_ci_low']:.5f}, {mens_row['ate_ci_high']:.5f}]`; "
            f"`Womens E-Mail` `{womens_row['ate']:.5f}`, CI "
            f"`[{'excludes' if womens_excl else 'includes'} 0]`: "
            f"`[{womens_row['ate_ci_low']:.5f}, {womens_row['ate_ci_high']:.5f}]`)"
        )

    # Decile 1-4 vs 5-10, monotonicity, conversion CI exclusions
    decile_summary_parts = []
    conv_ci_excl_zero = 0
    for model_name in DECILE_MODELS:
        for target in OUTCOME_TARGETS:
            df_dec = decile_tables[(model_name, target)]
            m14 = float(df_dec.loc[df_dec["decile"] <= 4, "uplift"].mean())
            m510 = float(df_dec.loc[df_dec["decile"] >= 5, "uplift"].mean())
            monotone = bool(np.all(np.diff(df_dec["uplift"].to_numpy(dtype=float)) <= 0.0))
            decile_summary_parts.append(
                f"`{model_name}` ({target}): deciles 1–4 mean `{m14:.5f}` vs deciles 5–10 mean "
                f"`{m510:.5f}` ({'monotone decreasing' if monotone else 'not monotone'})"
            )
            if target == "conversion":
                excl = ~((df_dec["ci_low"] <= 0.0) & (df_dec["ci_high"] >= 0.0))
                conv_ci_excl_zero += int(excl.sum())

    lines.extend(
        [
            "## Limitations",
            "",
            (
                "- **No within-seed model-fitting uncertainty**: Part 1 uses deterministic "
                "hyperparameters (`random_state=42`) per split, and Part 2 bootstraps only the "
                "test set with model scores fixed."
            ),
            (
                "- **Overlapping splits across seeds**: The split seeds `0..9` resample 70/30 "
                "partitions from the same 64,000-row dataset, so the resulting test sets overlap "
                "and are not independent experiments."
            ),
            (
                "- **Fixed hyperparameters**: All models use the fixed Phase 3 LightGBM and "
                "HistGradientBoosting defaults without per-seed or per-arm tuning."
            ),
            (
                "- **Hillstrom dataset scope only**: Results reflect one 64,000-row 2-week email "
                "campaign with intent-to-treat assignment (no email-open flags)."
            ),
            "",
            "## Findings",
            "",
            (
                f"- **ATE across {n_seeds} splits**: Conversion test ATE averages "
                f"`{conv_ate['mean']:.5f}` (SD `{conv_ate['sd']:.5f}`, range "
                f"`[{conv_ate['min']:.5f}, {conv_ate['max']:.5f}]`). Visit test ATE averages "
                f"`{visit_ate['mean']:.5f}` (SD `{visit_ate['sd']:.5f}`, range "
                f"`[{visit_ate['min']:.5f}, {visit_ate['max']:.5f}]`). Spend test ATE averages "
                f"`{spend_ate['mean']:.4f}` (SD `{spend_ate['sd']:.4f}`, range "
                f"`[{spend_ate['min']:.4f}, {spend_ate['max']:.4f}]`)."
            ),
            (
                f"- **Where seed 42 falls vs seeds 0..{n_seeds - 1}**: "
                f"Test ATE: {'; '.join(ate_comp_parts)}. "
                f"Test AUUC: {'; '.join(auuc_comp_parts)}."
            ),
            (
                f"- **Split-count caveat**: 'AUUC > 0 in k/{n_seeds} splits' counts overlapping "
                "splits and is not a significance test."
            ),
            (
                f"- **Learner vs response model across splits**: No learner exceeds the response "
                f"model in more than `{conv_max_wins}/{n_seeds}` seeds on conversion or "
                f"`{visit_max_wins}/{n_seeds}` seeds on visit."
            ),
            (
                f"- **Spend break-even cost across {n_seeds} splits (point estimates)**: "
                f"Using margin `{MARGIN_ASSUMPTION}` (ASSUMPTION) * spend ATE, the break-even "
                f"cost per contact has min `${float(np.min(breakeven)):.4f}`, mean "
                f"`${float(np.mean(breakeven)):.4f}`, and max `${float(np.max(breakeven)):.4f}`. "
                f"Target-all is profitable in `{prof_005}/{n_seeds}` splits at cost "
                f"`${COST_LEVELS_ASSUMPTION[0]:.2f}` (ASSUMPTION) and in `{prof_025}/{n_seeds}` "
                f"splits at cost `${COST_LEVELS_ASSUMPTION[1]:.2f}` (ASSUMPTION)."
            ),
        ]
    )

    for target in OUTCOME_TARGETS:
        sub = auuc_sum.loc[auuc_sum["target"] == target]
        parts = []
        for _, row in sub.iterrows():
            resp_part = (
                ""
                if row["n_gt_response"] is None or pd.isna(row["n_gt_response"])
                else f", > Response in {int(row['n_gt_response'])}/{int(row['n_seeds'])}"
            )
            parts.append(
                f"`{row['model']}` mean `{row['mean']:.5f}` "
                f"(range `[{row['min']:.5f}, {row['max']:.5f}]`, "
                f"> 0 in {int(row['n_gt_zero'])}/{int(row['n_seeds'])}{resp_part})"
            )
        lines.append(f"- **Seed AUUC ({target})**: " + "; ".join(parts) + ".")

    lines.append("- **Arms vs pooled ATE (seed 42)**: " + "; ".join(arm_summary_parts) + ".")

    for _, row in arm_df.iterrows():
        lines.append(
            f"- **Arm split ({row['arm']}, {row['target']}, {row['model']})**: "
            f"AUUC `{row['auuc']:.5f}` (95% CI `[{row['auuc_ci_low']:.5f}, "
            f"{row['auuc_ci_high']:.5f}]`), test ATE `{row['ate']:.5f}` "
            f"(95% CI `[{row['ate_ci_low']:.5f}, {row['ate_ci_high']:.5f}]`)."
        )

    lines.append(
        "- **Deciles (1–4 vs 5–10, monotonicity, conversion CIs)**: "
        + "; ".join(decile_summary_parts)
        + f"; across all 20 conversion deciles, `{conv_ci_excl_zero}` of 20 95% Wald CIs "
        "exclude 0 (expected by chance: about 1)."
    )

    for model_name in DECILE_MODELS:
        for target in OUTCOME_TARGETS:
            df_dec = decile_tables[(model_name, target)]
            top = df_dec.iloc[0]
            bot = df_dec.iloc[-1]
            max_row = df_dec.loc[df_dec["uplift"].idxmax()]
            min_row = df_dec.loc[df_dec["uplift"].idxmin()]
            n_above_ate = int((df_dec["uplift"] > ates_seed42[target]).sum())
            lines.append(
                f"- **Deciles ({model_name}, {target})**: Decile 1 uplift `{top['uplift']:.5f}` "
                f"(95% CI `[{top['ci_low']:+.5f}, {top['ci_high']:+.5f}]`), decile 10 uplift "
                f"`{bot['uplift']:.5f}` (95% CI `[{bot['ci_low']:+.5f}, {bot['ci_high']:+.5f}]`); "
                f"peak decile is #{int(max_row['decile'])} (`{max_row['uplift']:.5f}`), lowest is "
                f"#{int(min_row['decile'])} (`{min_row['uplift']:.5f}`), and `{n_above_ate}` of 10 "
                f"deciles exceed the test ATE (`{ates_seed42[target]:.5f}`)."
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Execute Phase 5a robustness checks and generate report and plots."""
    args = parse_args()
    n_seeds = 3 if args.quick else args.seeds
    if n_seeds < 1:
        raise ValueError(f"--seeds must be >= 1, got {n_seeds}")

    config = load_config(args.config)
    df = load_hillstrom(config.raw_data_path, verbose=False)

    print(f"Running Part 1: Seed stability across seeds 0..{n_seeds - 1}...")
    seed_results = run_seed_stability(df, seeds=range(n_seeds))
    print("\nPart 1 ATE summary:")
    print(seed_results["ate_summary"].to_string(index=False))
    print("\nPart 1 AUUC summary:")
    print(seed_results["auuc_summary"].to_string(index=False))

    print(f"\nRunning Seed {SPLIT_SEED} reference check via Part 1 path...")
    seed42_ate_rows, seed42_auuc_rows = evaluate_single_seed(df, seed=SPLIT_SEED)
    seed42_ates = pd.DataFrame(seed42_ate_rows)
    seed42_auucs = pd.DataFrame(seed42_auuc_rows)
    print("Seed 42 reference ATEs:")
    print(seed42_ates.to_string(index=False))
    print("Seed 42 reference AUUCs:")
    print(seed42_auucs.to_string(index=False))
    max_phase3_diff = assert_seed42_matches_phase3(seed42_auucs)
    print(
        f"Seed 42 Phase 3 AUUC assertion PASSED "
        f"(max |actual - expected| = {max_phase3_diff:.2e} <= {PHASE3_AUUC_TOL:.0e})"
    )

    train42, test42 = split_train_test(df, seed=SPLIT_SEED)
    print("\nRunning Part 2: Separate arm analysis on seed 42 split...")
    arm_df, _ = run_arm_analysis(train42, test42, n_boot=N_BOOT, boot_seed=BOOT_SEED)
    print(arm_df.to_string(index=False))

    print("\nRunning Part 3: Decile uplift analysis on seed 42 split...")
    t_te42 = test42["treatment"].to_numpy()
    ates_seed42 = {target: compute_ate(test42[target].to_numpy(), t_te42) for target in ATE_TARGETS}
    decile_tables: dict[tuple[str, str], pd.DataFrame] = {}
    for model_name in DECILE_MODELS:
        for target in OUTCOME_TARGETS:
            scores = fit_and_score_model(model_name, train42, test42, target)
            dec_df = compute_decile_uplift(test42[target].to_numpy(), t_te42, scores)
            decile_tables[(model_name, target)] = dec_df
            print(f"\nDecile uplift [{model_name} | {target}] (ATE={ates_seed42[target]:.5f}):")
            print(
                dec_df[["decile", "n", "n_treated", "n_control", "uplift", "ci_low", "ci_high"]]
                .round(5)
                .to_string(index=False)
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed_plot = plot_seed_stability(
        seed_results["per_seed_auuc"],
        seed_results["auuc_summary"],
        args.out_dir / "seed_stability.png",
    )
    decile_plot = plot_decile_uplift(
        decile_tables,
        ates_seed42,
        args.out_dir / "decile_uplift.png",
    )
    md_text = build_robustness_markdown(
        n_seeds=n_seeds,
        seed_results=seed_results,
        seed42_ates=seed42_ates,
        seed42_auucs=seed42_auucs,
        arm_df=arm_df,
        decile_tables=decile_tables,
        ates_seed42=ates_seed42,
    )
    md_path = args.out_dir / "robustness.md"
    md_path.write_text(md_text, encoding="utf-8")

    print("\nGenerated Phase 5a artifacts:")
    print(f"  - report: {md_path}")
    print(f"  - seed_stability: {seed_plot}")
    print(f"  - decile_uplift: {decile_plot}")


if __name__ == "__main__":
    main()
