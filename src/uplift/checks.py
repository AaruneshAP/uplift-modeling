"""Randomization, covariate balance, and outcome rate checks for Phase 1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

ARM_LEVELS: tuple[str, ...] = ("Mens E-Mail", "Womens E-Mail", "No E-Mail")
ARM_BALANCE_PAIRS: tuple[tuple[str, str], ...] = (
    ("Mens E-Mail", "No E-Mail"),
    ("Womens E-Mail", "No E-Mail"),
    ("Mens E-Mail", "Womens E-Mail"),
)
NUMERIC_BALANCE_COLS: tuple[str, ...] = ("recency", "history", "mens", "womens", "newbie")
CATEGORICAL_BALANCE_COLS: tuple[str, ...] = ("zip_code", "channel")
OUTCOME_COLS: tuple[str, ...] = ("visit", "conversion")


@dataclass(frozen=True)
class SrmResult:
    """Result of a chi-square sample ratio mismatch check against equal thirds."""

    counts: dict[str, int]
    expected: float
    statistic: float
    p_value: float
    passed: bool


def check_srm_counts(counts: Mapping[str, int], alpha: float = 0.05) -> SrmResult:
    """Run a chi-square goodness-of-fit test against equal arm proportions.

    Args:
        counts: Mapping of arm name to observed row count.
        alpha: Significance threshold below which an imbalance is flagged.

    Returns:
        An ``SrmResult`` with observed counts, expected count, test statistic, and p-value.
    """
    if not counts:
        raise ValueError("counts mapping must not be empty")
    observed = [int(v) for v in counts.values()]
    total = sum(observed)
    if total <= 0:
        raise ValueError("Total observed count must be positive")

    expected_per_arm = total / len(observed)
    expected = [expected_per_arm] * len(observed)
    chisq = stats.chisquare(f_obs=observed, f_exp=expected)
    p_val = float(chisq.pvalue)
    return SrmResult(
        counts={k: int(v) for k, v in counts.items()},
        expected=float(expected_per_arm),
        statistic=float(chisq.statistic),
        p_value=p_val,
        passed=p_val >= alpha,
    )


def check_srm(
    df: pd.DataFrame,
    arm_col: str = "arm",
    arms: Sequence[str] = ARM_LEVELS,
    alpha: float = 0.05,
) -> SrmResult:
    """Check sample ratio mismatch across experimental arms in a DataFrame.

    Args:
        df: Validated experiment DataFrame.
        arm_col: Column containing experimental arm labels.
        arms: Expected arm labels in canonical order.
        alpha: Significance level for the chi-square test.

    Returns:
        An ``SrmResult`` summarizing the chi-square goodness-of-fit test.
    """
    value_counts = df[arm_col].value_counts().to_dict()
    ordered_counts = {arm: int(value_counts.get(arm, 0)) for arm in arms}
    return check_srm_counts(ordered_counts, alpha=alpha)


def compute_smd(
    treated: Sequence[float] | pd.Series, control: Sequence[float] | pd.Series
) -> float:
    """Compute the standardized mean difference (treated minus control).

    Uses the pooled standard deviation ``sqrt((s_t^2 + s_c^2) / 2)`` with ``ddof=1``.

    Args:
        treated: Observations in the treatment group.
        control: Observations in the control group.

    Returns:
        Standardized mean difference. Returns ``0.0`` when both groups are constant
        and equal.
    """
    x_t = np.asarray(treated, dtype=float)
    x_c = np.asarray(control, dtype=float)
    if x_t.size < 2 or x_c.size < 2:
        raise ValueError("Both treated and control groups require at least 2 observations for SMD")

    mean_t = float(np.mean(x_t))
    mean_c = float(np.mean(x_c))
    var_t = float(np.var(x_t, ddof=1))
    var_c = float(np.var(x_c, ddof=1))
    pooled_sd = float(np.sqrt((var_t + var_c) / 2.0))
    if pooled_sd == 0.0:
        return 0.0 if mean_t == mean_c else float(np.copysign(np.inf, mean_t - mean_c))
    return (mean_t - mean_c) / pooled_sd


def _compute_two_group_balance(
    df: pd.DataFrame,
    group_a_mask: pd.Series,
    group_b_mask: pd.Series,
    smd_threshold: float,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    comparison: str | None = None,
) -> pd.DataFrame:
    """Compute SMDs and Welch t-test p-values between two boolean masks on ``df``."""
    if not group_a_mask.any() or not group_b_mask.any():
        raise ValueError("Both comparison groups must be non-empty")

    rows: list[dict[str, object]] = []

    def _add_row(feature: str, x_a: pd.Series, x_b: pd.Series, p_val: float | None) -> None:
        smd = compute_smd(x_a, x_b)
        row: dict[str, object] = {}
        if comparison is not None:
            row["comparison"] = comparison
        row.update(
            {
                "feature": feature,
                "mean_treated": float(x_a.mean()),
                "mean_control": float(x_b.mean()),
                "smd": smd,
                "abs_smd": abs(smd),
                "flagged": abs(smd) > smd_threshold,
                "welch_p_value": p_val,
            }
        )
        rows.append(row)

    for col in numeric_cols:
        x_a = df.loc[group_a_mask, col].astype(float)
        x_b = df.loc[group_b_mask, col].astype(float)
        if float(x_a.var(ddof=1)) == 0.0 and float(x_b.var(ddof=1)) == 0.0:
            p_val = 1.0 if float(x_a.mean()) == float(x_b.mean()) else 0.0
        else:
            _, p_val = stats.ttest_ind(x_a, x_b, equal_var=False)
        _add_row(col, x_a, x_b, float(p_val))

    if categorical_cols:
        dummies = pd.get_dummies(df[list(categorical_cols)], dtype=float)
        for col in sorted(dummies.columns):
            _add_row(str(col), dummies.loc[group_a_mask, col], dummies.loc[group_b_mask, col], None)

    return pd.DataFrame(rows)


def compute_covariate_balance(
    df: pd.DataFrame,
    treatment_col: str = "treatment",
    smd_threshold: float = 0.1,
    numeric_cols: Sequence[str] = NUMERIC_BALANCE_COLS,
    categorical_cols: Sequence[str] = CATEGORICAL_BALANCE_COLS,
) -> pd.DataFrame:
    """Assess pre-treatment covariate balance between any-email treatment and control.

    Computes SMDs for numeric columns and one-hot encoded categorical columns, flags
    ``|SMD| > smd_threshold``, and computes Welch t-test p-values for numeric columns.

    Args:
        df: Experiment DataFrame.
        treatment_col: Binary indicator column (1 = treated, 0 = control).
        smd_threshold: Absolute SMD cutoff above which a covariate is flagged.
        numeric_cols: Numeric/binary pre-treatment covariates.
        categorical_cols: Categorical pre-treatment covariates to one-hot encode.

    Returns:
        DataFrame with balance diagnostics sorted by feature order.
    """
    return _compute_two_group_balance(
        df=df,
        group_a_mask=df[treatment_col] == 1,
        group_b_mask=df[treatment_col] == 0,
        smd_threshold=smd_threshold,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )


def compute_arm_covariate_balance(
    df: pd.DataFrame,
    arm_col: str = "arm",
    arm_pairs: Sequence[tuple[str, str]] = ARM_BALANCE_PAIRS,
    smd_threshold: float = 0.1,
    numeric_cols: Sequence[str] = NUMERIC_BALANCE_COLS,
    categorical_cols: Sequence[str] = CATEGORICAL_BALANCE_COLS,
) -> pd.DataFrame:
    """Assess pairwise pre-treatment covariate balance across individual arms.

    Defaults to ``Mens E-Mail vs No E-Mail``, ``Womens E-Mail vs No E-Mail``, and
    ``Mens E-Mail vs Womens E-Mail``.

    Args:
        df: Experiment DataFrame.
        arm_col: Column containing experimental arm labels.
        arm_pairs: Ordered ``(arm_a, arm_b)`` pairs to compare (SMD is ``arm_a - arm_b``).
        smd_threshold: Absolute SMD cutoff above which a covariate is flagged.
        numeric_cols: Numeric/binary pre-treatment covariates.
        categorical_cols: Categorical pre-treatment covariates to one-hot encode.

    Returns:
        Concatenated DataFrame of pairwise balance diagnostics with a ``comparison`` column.
    """
    frames = [
        _compute_two_group_balance(
            df=df,
            group_a_mask=df[arm_col] == arm_a,
            group_b_mask=df[arm_col] == arm_b,
            smd_threshold=smd_threshold,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            comparison=f"{arm_a} vs {arm_b}",
        )
        for arm_a, arm_b in arm_pairs
    ]
    return pd.concat(frames, ignore_index=True)


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Compute a proportion and its Wilson score confidence interval.

    Args:
        successes: Number of positive outcomes.
        n: Total number of trials.
        alpha: Two-sided significance level (0.05 for a 95% interval).

    Returns:
        Tuple of ``(rate, ci_low, ci_high)``.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if successes < 0 or successes > n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")

    p_hat = successes / n
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z * float(np.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n)))) / denom
    ci_low = 0.0 if successes == 0 else max(0.0, center - half_width)
    ci_high = 1.0 if successes == n else min(1.0, center + half_width)
    return float(p_hat), float(ci_low), float(ci_high)


def compute_outcome_rates(
    df: pd.DataFrame,
    arm_col: str = "arm",
    arms: Sequence[str] = ARM_LEVELS,
    outcomes: Sequence[str] = OUTCOME_COLS,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute outcome rates and Wilson confidence intervals per experimental arm.

    Args:
        df: Experiment DataFrame.
        arm_col: Column containing experimental arm labels.
        arms: Ordered sequence of arm names.
        outcomes: Binary outcome columns.
        alpha: Two-sided significance level for confidence intervals.

    Returns:
        DataFrame with ``arm``, ``outcome``, ``n``, ``successes``, ``rate``,
        ``ci_low``, and ``ci_high``.
    """
    rows: list[dict[str, object]] = []
    for outcome in outcomes:
        for arm in arms:
            subset = df.loc[df[arm_col] == arm, outcome]
            n = int(len(subset))
            successes = int(subset.sum())
            rate, ci_low, ci_high = wilson_interval(successes, n, alpha=alpha)
            rows.append(
                {
                    "arm": arm,
                    "outcome": outcome,
                    "n": n,
                    "successes": successes,
                    "rate": rate,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return pd.DataFrame(rows)


def diff_in_proportions_ci(
    successes_treated: int,
    n_treated: int,
    successes_control: int,
    n_control: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute difference in two independent proportions and its Wald 95% CI.

    Args:
        successes_treated: Positive outcomes in the treated arm.
        n_treated: Sample size in the treated arm.
        successes_control: Positive outcomes in the control arm.
        n_control: Sample size in the control arm.
        alpha: Two-sided significance level.

    Returns:
        Tuple of ``(diff, ci_low, ci_high)``.
    """
    if n_treated <= 0 or n_control <= 0:
        raise ValueError("Both treated and control sample sizes must be positive")
    p_t = successes_treated / n_treated
    p_c = successes_control / n_control
    diff = p_t - p_c
    se = float(np.sqrt(p_t * (1.0 - p_t) / n_treated + p_c * (1.0 - p_c) / n_control))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return float(diff), float(diff - z * se), float(diff + z * se)


def compute_naive_effects(
    df: pd.DataFrame,
    arm_col: str = "arm",
    control_arm: str = "No E-Mail",
    treatment_arms: Sequence[str] = ("Mens E-Mail", "Womens E-Mail"),
    outcomes: Sequence[str] = OUTCOME_COLS,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute naive difference-in-rates preview (each email arm vs No E-Mail).

    This is a diagnostic preview only and not an uplift model.

    Args:
        df: Experiment DataFrame.
        arm_col: Column containing experimental arm labels.
        control_arm: Baseline control arm label.
        treatment_arms: Treated arm labels to compare against ``control_arm``.
        outcomes: Binary outcome columns.
        alpha: Two-sided significance level.

    Returns:
        DataFrame with naive rate differences and confidence intervals.
    """
    rows: list[dict[str, object]] = []
    ctrl_df = df.loc[df[arm_col] == control_arm]
    n_ctrl = int(len(ctrl_df))

    for outcome in outcomes:
        k_ctrl = int(ctrl_df[outcome].sum())
        rate_ctrl = k_ctrl / n_ctrl
        for arm in treatment_arms:
            trt_df = df.loc[df[arm_col] == arm]
            n_trt = int(len(trt_df))
            k_trt = int(trt_df[outcome].sum())
            rate_trt = k_trt / n_trt
            diff, ci_low, ci_high = diff_in_proportions_ci(
                k_trt, n_trt, k_ctrl, n_ctrl, alpha=alpha
            )
            rows.append(
                {
                    "arm": arm,
                    "baseline_arm": control_arm,
                    "outcome": outcome,
                    "rate_treated": rate_trt,
                    "rate_control": rate_ctrl,
                    "diff": diff,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return pd.DataFrame(rows)


def verify_sanity_ranges(
    df: pd.DataFrame,
    expected_visit: float = 0.147,
    visit_tol: float = 0.025,
    expected_conversion: float = 0.009,
    conversion_tol: float = 0.005,
) -> dict[str, float]:
    """Verify overall visit and conversion rates are near published documentation ranges.

    Args:
        df: Validated Hillstrom DataFrame.
        expected_visit: Reference overall visit rate (~0.147).
        visit_tol: Maximum allowed absolute deviation for visit rate.
        expected_conversion: Reference overall conversion rate (~0.009).
        conversion_tol: Maximum allowed absolute deviation for conversion rate.

    Returns:
        Dictionary of observed ``visit_rate`` and ``conversion_rate``.

    Raises:
        ValueError: If observed rates deviate far from published documentation.
    """
    visit_rate = float(df["visit"].mean())
    conversion_rate = float(df["conversion"].mean())

    if abs(visit_rate - expected_visit) > visit_tol:
        raise ValueError(
            f"Overall visit rate {visit_rate:.6f} is far from expected ~{expected_visit:.3f}"
        )
    if abs(conversion_rate - expected_conversion) > conversion_tol:
        raise ValueError(
            f"Overall conversion rate {conversion_rate:.6f} is far from "
            f"expected ~{expected_conversion:.3f}"
        )

    return {"visit_rate": visit_rate, "conversion_rate": conversion_rate}
