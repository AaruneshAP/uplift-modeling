"""Pure profit calculations from aggregated top-k targeting statistics."""

from __future__ import annotations

import pandas as pd


def profit_per_1000(
    inputs_for_model: pd.DataFrame,
    k_pct: int,
    margin: float,
    cost: float,
) -> float:
    """Incremental profit per 1,000 customers at targeting fraction ``k_pct`` (0..100).

    Matches Phase 4's ``n_S * [margin * (mean_t - mean_c) - cost]`` scaled per 1,000 total
    test customers:

        1000 * [margin * (mean spend treated - mean spend control) - cost] * n_targeted / n_test

    Returns ``0.0`` when ``k_pct == 0`` (contact no one) and ``float("nan")`` when either the
    treated or control group inside the targeted prefix is empty.
    """
    if k_pct == 0:
        return 0.0
    if k_pct < 0 or k_pct > 100:
        raise ValueError(f"k_pct must be between 0 and 100, got {k_pct}")

    n_test_rows = inputs_for_model.loc[inputs_for_model["k_pct"] == 100, "n_targeted"]
    if n_test_rows.empty:
        raise ValueError("inputs_for_model must contain a k_pct == 100 row to determine n_test")
    n_test = float(n_test_rows.iloc[0])
    if n_test <= 0:
        return float("nan")

    selected = inputs_for_model.loc[inputs_for_model["k_pct"] == k_pct]
    if selected.empty:
        raise ValueError(f"inputs_for_model has no row for k_pct={k_pct}")

    row = selected.iloc[0]
    n_targeted = float(row["n_targeted"])
    n_treated = float(row["n_treated"])
    n_control = float(row["n_control"])
    if n_targeted <= 0 or n_treated <= 0 or n_control <= 0:
        return float("nan")

    mean_t = float(row["spend_treated_sum"]) / n_treated
    mean_c = float(row["spend_control_sum"]) / n_control
    return 1000.0 * (margin * (mean_t - mean_c) - cost) * n_targeted / n_test


def profit_curve_from_inputs(
    inputs_for_model: pd.DataFrame,
    margin: float,
    cost: float,
) -> pd.DataFrame:
    """Evaluate ``profit_per_1000`` across k_pct = 0..100 for one model."""
    rows = [
        {"k_pct": k_pct, "profit_per_1000": profit_per_1000(inputs_for_model, k_pct, margin, cost)}
        for k_pct in range(0, 101)
    ]
    return pd.DataFrame(rows)
