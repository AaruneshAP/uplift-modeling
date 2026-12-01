"""Reporting utilities: diagnostic plots and markdown summary for Phase 1."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from uplift.checks import SrmResult  # noqa: E402
from uplift.config import Phase1Config  # noqa: E402


def plot_smd_love(
    balance_df: pd.DataFrame,
    output_path: Path,
    threshold: float = 0.1,
    arm_balance_df: pd.DataFrame | None = None,
) -> Path:
    """Create a love plot of standardized mean differences with ±threshold lines.

    Plots any-email vs control SMDs on the left panel and, when provided, pairwise
    per-arm SMDs on the right panel sharing the same feature ordering.

    Args:
        balance_df: DataFrame returned by ``compute_covariate_balance``.
        output_path: Destination PNG file path.
        threshold: Absolute SMD balance threshold (default 0.1).
        arm_balance_df: Optional DataFrame returned by ``compute_arm_covariate_balance``.

    Returns:
        Path to the saved PNG figure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = balance_df.sort_values("abs_smd", ascending=True).reset_index(drop=True)
    feature_order = ordered["feature"].tolist()
    y_pos = np.arange(len(feature_order))

    if arm_balance_df is not None and not arm_balance_df.empty:
        fig, (ax_left, ax_right) = plt.subplots(
            1, 2, figsize=(13.0, max(4.8, 0.42 * len(ordered) + 1.5)), sharey=True
        )
        max_abs = max(
            float(ordered["abs_smd"].max()),
            float(arm_balance_df["abs_smd"].max()),
            threshold,
        )
    else:
        fig, ax_left = plt.subplots(figsize=(8.5, max(4.5, 0.42 * len(ordered) + 1.5)))
        ax_right = None
        max_abs = max(float(ordered["abs_smd"].max()), threshold)

    pad = max(0.02, max_abs * 0.2)
    xlim = (-(max_abs + pad), max_abs + pad)

    def _decorate_axis(ax: plt.Axes, title: str, xlabel: str) -> None:
        ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="-")
        ax.axvline(
            threshold,
            color="#d62728",
            linewidth=1.2,
            linestyle="--",
            label=f"±{threshold} threshold",
        )
        ax.axvline(-threshold, color="#d62728", linewidth=1.2, linestyle="--")
        ax.set_xlim(xlim)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x", linestyle=":", alpha=0.6)

    colors = ["#d62728" if flag else "#1f77b4" for flag in ordered["flagged"]]
    ax_left.hlines(y=y_pos, xmin=0.0, xmax=ordered["smd"], color="#aec7e8", linewidth=2.0)
    ax_left.scatter(ordered["smd"], y_pos, c=colors, s=55, zorder=3)
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(feature_order)
    _decorate_axis(
        ax_left,
        title="Any E-Mail vs No E-Mail",
        xlabel="Standardized Mean Difference",
    )
    ax_left.legend(loc="lower right")

    if ax_right is not None and arm_balance_df is not None:
        series_styles = [
            ("#1f77b4", "o"),
            ("#ff7f0e", "s"),
            ("#2ca02c", "^"),
        ]
        comparisons = list(dict.fromkeys(arm_balance_df["comparison"].tolist()))
        feature_to_y = {feat: idx for idx, feat in enumerate(feature_order)}
        for idx, comparison in enumerate(comparisons):
            sub = arm_balance_df.loc[arm_balance_df["comparison"] == comparison]
            y_vals = [feature_to_y[str(feat)] for feat in sub["feature"]]
            color, marker = series_styles[idx % len(series_styles)]
            ax_right.scatter(
                sub["smd"],
                y_vals,
                color=color,
                marker=marker,
                s=52,
                alpha=0.9,
                zorder=3,
                label=comparison,
            )
        _decorate_axis(
            ax_right,
            title="Pairwise Per-Arm Balance",
            xlabel="Standardized Mean Difference",
        )
        ax_right.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Pre-Treatment Covariate Balance (Love Plot)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_outcome_rates(rates_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot per-arm visit and conversion rates with 95% Wilson confidence intervals.

    Args:
        rates_df: DataFrame returned by ``compute_outcome_rates``.
        output_path: Destination PNG file path.

    Returns:
        Path to the saved PNG figure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    outcomes = list(dict.fromkeys(rates_df["outcome"].tolist()))

    fig, axes = plt.subplots(1, len(outcomes), figsize=(5.2 * len(outcomes), 4.6))
    if len(outcomes) == 1:
        axes = [axes]

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for ax, outcome in zip(axes, outcomes, strict=True):
        sub = rates_df.loc[rates_df["outcome"] == outcome].reset_index(drop=True)
        x = np.arange(len(sub))
        rates = sub["rate"].to_numpy(dtype=float)
        yerr_low = rates - sub["ci_low"].to_numpy(dtype=float)
        yerr_high = sub["ci_high"].to_numpy(dtype=float) - rates

        bars = ax.bar(
            x,
            rates,
            yerr=[yerr_low, yerr_high],
            capsize=5,
            color=palette[: len(sub)],
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.8,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(sub["arm"], rotation=12, ha="right")
        ax.set_ylabel("Rate")
        ax.set_title(f"{outcome.capitalize()} Rate (95% Wilson CI)")
        ax.grid(axis="y", linestyle=":", alpha=0.6)

        y_top = float(sub["ci_high"].max())
        ax.set_ylim(0.0, y_top * 1.22 if y_top > 0 else 0.1)

        for bar, rate, hi in zip(bars, rates, sub["ci_high"], strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                float(hi) + y_top * 0.03,
                f"{rate:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("Outcome Rates by Experimental Arm (95% Wilson Intervals)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _format_p_value(p_val: float | None) -> str:
    if p_val is None or pd.isna(p_val):
        return "—"
    if p_val < 1e-4:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def build_summary_markdown(
    config: Phase1Config,
    n_rows: int,
    data_source: str,
    sanity_rates: dict[str, float],
    srm_result: SrmResult,
    balance_df: pd.DataFrame,
    arm_balance_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    naive_df: pd.DataFrame,
) -> str:
    """Build the Phase 1 markdown report strictly from observed diagnostic outputs.

    Args:
        config: Loaded Phase 1 configuration.
        n_rows: Number of validated rows in the dataset.
        data_source: Source used to obtain the dataset.
        sanity_rates: Observed overall ``visit_rate`` and ``conversion_rate``.
        srm_result: Sample ratio mismatch chi-square result.
        balance_df: Any-email vs control covariate balance table.
        arm_balance_df: Pairwise per-arm covariate balance table.
        rates_df: Per-arm outcome rates with Wilson intervals.
        naive_df: Naive difference-in-rates preview table.

    Returns:
        Formatted markdown string.
    """
    lines: list[str] = [
        "# Phase 1 Randomization & Baseline Diagnostics",
        "",
        "## Dataset & Run Metadata",
        "",
        f"- **Dataset**: `{config.dataset_name}` ({n_rows:,} rows)",
        f"- **Data source**: {data_source}",
        f"- **Random seed**: `{config.seed}`",
        f"- **Significance level (alpha)**: `{config.alpha}`",
        f"- **SMD threshold**: `±{config.smd_threshold}`",
        f"- **Overall visit rate**: `{sanity_rates['visit_rate']:.6f}`",
        f"- **Overall conversion rate**: `{sanity_rates['conversion_rate']:.6f}`",
        "",
        "## 1. Sample Ratio Mismatch (Chi-Square Goodness-of-Fit vs Equal Thirds)",
        "",
        "| Arm | Observed Count | Expected Count | Difference |",
        "| --- | ---: | ---: | ---: |",
    ]

    for arm, count in srm_result.counts.items():
        diff = count - srm_result.expected
        lines.append(f"| {arm} | {count:,} | {srm_result.expected:,.2f} | {diff:+,.2f} |")

    srm_status = "PASS" if srm_result.passed else "FAIL"
    lines.extend(
        [
            "",
            (
                f"- **Chi-square statistic**: `{srm_result.statistic:.4f}` | "
                f"**p-value**: `{_format_p_value(srm_result.p_value)}` | "
                f"**Result (`p >= {config.alpha}`)**: **{srm_status}**"
            ),
            "",
            "## 2. Covariate Balance (Any E-Mail vs No E-Mail)",
            "",
            "| Feature | Mean (Any E-Mail) | Mean (No E-Mail) | SMD | |SMD| | Flagged (|SMD| > "
            f"{config.smd_threshold}) | Welch t-test p-value |",
            "| --- | ---: | ---: | ---: | ---: | :---: | ---: |",
        ]
    )

    for _, row in balance_df.iterrows():
        flag_str = "YES" if bool(row["flagged"]) else "No"
        p_str = _format_p_value(row["welch_p_value"])
        lines.append(
            f"| `{row['feature']}` | {row['mean_treated']:.4f} | {row['mean_control']:.4f} | "
            f"{row['smd']:+.4f} | {row['abs_smd']:.4f} | {flag_str} | {p_str} |"
        )

    lines.extend(
        [
            "",
            "### 2b. Per-Arm Pairwise Covariate Balance (Mens vs Womens vs No E-Mail)",
            "",
            f"| Comparison | Feature | Mean (Arm A) | Mean (Arm B) | SMD | |SMD| | "
            f"Flagged (|SMD| > {config.smd_threshold}) | Welch t-test p-value |",
            "| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: |",
        ]
    )

    for _, row in arm_balance_df.iterrows():
        flag_str = "YES" if bool(row["flagged"]) else "No"
        p_str = _format_p_value(row["welch_p_value"])
        lines.append(
            f"| {row['comparison']} | `{row['feature']}` | {row['mean_treated']:.4f} | "
            f"{row['mean_control']:.4f} | {row['smd']:+.4f} | {row['abs_smd']:.4f} | "
            f"{flag_str} | {p_str} |"
        )

    lines.extend(
        [
            "",
            "![Covariate Balance Love Plot](smd_balance.png)",
            "",
            "## 3. Outcome Rates per Arm (95% Wilson Intervals)",
            "",
            "| Outcome | Arm | N | Successes | Rate | 95% Wilson CI Low | 95% Wilson CI High |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for _, row in rates_df.iterrows():
        lines.append(
            f"| {row['outcome']} | {row['arm']} | {int(row['n']):,} | "
            f"{int(row['successes']):,} | {row['rate']:.6f} | "
            f"{row['ci_low']:.6f} | {row['ci_high']:.6f} |"
        )

    lines.extend(
        [
            "",
            "![Outcome Rates by Arm](outcome_rates.png)",
            "",
            "## 4. Naive Effect Preview vs No E-Mail (Diagnostic Preview Only — Not a Model)",
            "",
            "> This table reports raw unadjusted differences in arm-level proportions as a "
            "sanity preview only. It is not a predictive or heterogeneous uplift model.",
            "",
            "| Outcome | Arm vs No E-Mail | Rate (Arm) | Rate (No E-Mail) | "
            "Difference | 95% CI Low | 95% CI High |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for _, row in naive_df.iterrows():
        lines.append(
            f"| {row['outcome']} | {row['arm']} | {row['rate_treated']:.6f} | "
            f"{row['rate_control']:.6f} | {row['diff']:+.6f} | "
            f"{row['ci_low']:+.6f} | {row['ci_high']:+.6f} |"
        )

    max_abs_smd = float(balance_df["abs_smd"].max())
    max_smd_feature = str(balance_df.loc[balance_df["abs_smd"].idxmax(), "feature"])
    flagged_count = int(balance_df["flagged"].sum())

    numeric_pvals = balance_df.dropna(subset=["welch_p_value"])
    min_welch_p = float(numeric_pvals["welch_p_value"].min())
    min_welch_feature = str(numeric_pvals.loc[numeric_pvals["welch_p_value"].idxmin(), "feature"])

    arm_flagged_count = int(arm_balance_df["flagged"].sum())
    arm_max_idx = arm_balance_df["abs_smd"].idxmax()
    arm_max_abs_smd = float(arm_balance_df.loc[arm_max_idx, "abs_smd"])
    arm_max_feature = str(arm_balance_df.loc[arm_max_idx, "feature"])
    arm_max_comp = str(arm_balance_df.loc[arm_max_idx, "comparison"])
    arm_num_pvals = arm_balance_df.dropna(subset=["welch_p_value"])
    arm_min_p_idx = arm_num_pvals["welch_p_value"].idxmin()
    arm_min_welch_p = float(arm_num_pvals.loc[arm_min_p_idx, "welch_p_value"])
    arm_min_welch_feat = str(arm_num_pvals.loc[arm_min_p_idx, "feature"])
    arm_min_welch_comp = str(arm_num_pvals.loc[arm_min_p_idx, "comparison"])

    visit_mens = naive_df.loc[
        (naive_df["outcome"] == "visit") & (naive_df["arm"] == "Mens E-Mail")
    ].iloc[0]
    visit_womens = naive_df.loc[
        (naive_df["outcome"] == "visit") & (naive_df["arm"] == "Womens E-Mail")
    ].iloc[0]
    conv_mens = naive_df.loc[
        (naive_df["outcome"] == "conversion") & (naive_df["arm"] == "Mens E-Mail")
    ].iloc[0]
    conv_womens = naive_df.loc[
        (naive_df["outcome"] == "conversion") & (naive_df["arm"] == "Womens E-Mail")
    ].iloc[0]

    lines.extend(
        [
            "",
            "## Findings",
            "",
            (
                f"- **Randomization split (SRM)**: Across `{n_rows:,}` rows "
                f"(expected `{srm_result.expected:,.2f}` per arm), observed arm counts are "
                + ", ".join(f"`{arm}`: `{cnt:,}`" for arm, cnt in srm_result.counts.items())
                + f". The chi-square goodness-of-fit statistic is `{srm_result.statistic:.4f}` "
                f"(`p = {_format_p_value(srm_result.p_value)}`), so there is "
                + (
                    "no statistically significant sample ratio mismatch"
                    if srm_result.passed
                    else "a statistically significant sample ratio mismatch"
                )
                + f" at `alpha = {config.alpha}`."
            ),
            (
                f"- **Covariate balance (Any E-Mail vs No E-Mail)**: `{flagged_count}` of "
                f"`{len(balance_df)}` checked features exceed `|SMD| > {config.smd_threshold}`. "
                f"The largest imbalance is `{max_smd_feature}` with `|SMD| = {max_abs_smd:.4f}`. "
                f"Among numeric features, the smallest Welch t-test p-value is "
                f"`{_format_p_value(min_welch_p)}` (`{min_welch_feature}`)."
            ),
            (
                f"- **Per-arm covariate balance**: Across all `{len(arm_balance_df)}` pairwise "
                f"arm-feature checks (`Mens E-Mail vs No E-Mail`, `Womens E-Mail vs No E-Mail`, "
                f"`Mens E-Mail vs Womens E-Mail`), `{arm_flagged_count}` exceed "
                f"`|SMD| > {config.smd_threshold}`. The largest pairwise imbalance is "
                f"`{arm_max_feature}` in `{arm_max_comp}` (`|SMD| = {arm_max_abs_smd:.4f}`), "
                f"and the smallest numeric Welch t-test p-value is "
                f"`{_format_p_value(arm_min_welch_p)}` (`{arm_min_welch_feat}` in "
                f"`{arm_min_welch_comp}`)."
            ),
            (
                f"- **Overall outcome sanity**: Overall visit rate is "
                f"`{sanity_rates['visit_rate']:.6f}` and overall conversion rate is "
                f"`{sanity_rates['conversion_rate']:.6f}`."
            ),
            (
                f"- **Naive visit lift preview**: `Mens E-Mail` shows `{visit_mens['diff']:+.6f}` "
                f"(95% CI `[{visit_mens['ci_low']:+.6f}, {visit_mens['ci_high']:+.6f}]`) and "
                f"`Womens E-Mail` shows `{visit_womens['diff']:+.6f}` "
                f"(95% CI `[{visit_womens['ci_low']:+.6f}, {visit_womens['ci_high']:+.6f}]`) "
                f"relative to `No E-Mail` (`{visit_mens['rate_control']:.6f}`)."
            ),
            (
                f"- **Naive conversion lift preview**: `Mens E-Mail` shows "
                f"`{conv_mens['diff']:+.6f}` (95% CI "
                f"`[{conv_mens['ci_low']:+.6f}, {conv_mens['ci_high']:+.6f}]`) and "
                f"`Womens E-Mail` shows `{conv_womens['diff']:+.6f}` (95% CI "
                f"`[{conv_womens['ci_low']:+.6f}, {conv_womens['ci_high']:+.6f}]`) "
                f"relative to `No E-Mail` (`{conv_mens['rate_control']:.6f}`)."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_phase1_reports(
    config: Phase1Config,
    n_rows: int,
    data_source: str,
    sanity_rates: dict[str, float],
    srm_result: SrmResult,
    balance_df: pd.DataFrame,
    arm_balance_df: pd.DataFrame,
    rates_df: pd.DataFrame,
    naive_df: pd.DataFrame,
) -> dict[str, Path]:
    """Write all Phase 1 markdown and figure artifacts into ``config.reports_dir``.

    Returns:
        Mapping of artifact names to saved file paths.
    """
    reports_dir = config.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    smd_plot = plot_smd_love(
        balance_df,
        reports_dir / "smd_balance.png",
        threshold=config.smd_threshold,
        arm_balance_df=arm_balance_df,
    )
    rates_plot = plot_outcome_rates(rates_df, reports_dir / "outcome_rates.png")
    summary_md = build_summary_markdown(
        config=config,
        n_rows=n_rows,
        data_source=data_source,
        sanity_rates=sanity_rates,
        srm_result=srm_result,
        balance_df=balance_df,
        arm_balance_df=arm_balance_df,
        rates_df=rates_df,
        naive_df=naive_df,
    )
    summary_path = reports_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    return {
        "summary": summary_path,
        "smd_balance": smd_plot,
        "outcome_rates": rates_plot,
    }
