"""Unit tests for the from-scratch uplift metrics."""

from __future__ import annotations

import numpy as np

from uplift.metrics import auuc, crosscheck_sklift, qini_curve, qini_from_ranked, uplift_at_k


def _synthetic(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomized frame with a known heterogeneous effect; returns y, t, true tau."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=n)
    t = rng.integers(0, 2, size=n)
    tau = np.where(x > 0.5, 0.3, -0.1)
    p = 0.2 + t * tau
    y = (rng.uniform(size=n) < p).astype(int)
    return y, t, tau + 0.01 * x  # tiny tilt avoids ties


def test_hand_computed_value_and_perfect_vs_reversed() -> None:
    # Ranked order: (t=1,y=1), (t=0,y=0), (t=1,y=0), (t=0,y=1).
    # Qini at q=0,.25,.5,.75,1 is 0,0,1,1,0 -> area 0.5 -> AUUC 0.5 / 4 = 0.125.
    y = np.array([1, 0, 0, 1])
    t = np.array([1, 0, 1, 0])
    scores = np.array([4.0, 3.0, 2.0, 1.0])
    q, qini = qini_curve(y, t, scores)
    np.testing.assert_allclose(qini, [0, 0, 1, 1, 0])
    assert abs(auuc(y, t, scores) - 0.125) < 1e-12

    yb, tb, tau = _synthetic(20_000, seed=1)
    perfect = auuc(yb, tb, tau)
    reversed_ = auuc(yb, tb, -tau)
    assert perfect > 0.0
    assert reversed_ < 0.0
    assert perfect > reversed_


def test_random_ranking_is_near_zero() -> None:
    y, t, _ = _synthetic(200_000, seed=2)
    scores = np.random.default_rng(3).uniform(size=len(y))
    assert abs(auuc(y, t, scores)) < 0.01


def test_zero_controls_in_prefix_returns_zero() -> None:
    # The first two ranked rows are treated only, so N_c = 0 and the Qini value must be 0.
    y_ranked = np.array([1, 1, 0, 1])
    t_ranked = np.array([1, 1, 0, 0])
    qini = qini_from_ranked(y_ranked, t_ranked)
    assert qini[1] == 0.0
    assert qini[2] == 0.0
    # q=3/4: Y_t=2, Y_c=0 -> 2 ; q=1: Y_t=2, Y_c=1, N_t=2, N_c=2 -> 1.
    np.testing.assert_allclose(qini, [0, 0, 0, 2, 1])


def test_uplift_at_k() -> None:
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    t = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    scores = np.arange(10, 0, -1, dtype=float)
    # Top 40%: rows 0-3 -> treated rate 1.0, control rate 0.0.
    assert uplift_at_k(y, t, scores, 0.4) == 1.0


def test_crosscheck_against_sklift() -> None:
    y, t, tau = _synthetic(5_000, seed=42)
    res = crosscheck_sklift(y, t, tau)
    assert res["max_abs_qini_diff"] < 1e-6
    assert res["abs_auuc_diff_row"] < 1e-9
    assert res["abs_auuc_diff_collapsed"] < 1e-9


def test_tie_collapsed_matches_sklift_with_ties() -> None:
    rng = np.random.default_rng(7)
    y, t, _ = _synthetic(5_000, seed=7)
    scores = rng.integers(0, 20, size=len(y)).astype(float)  # heavy ties
    res = crosscheck_sklift(y, t, scores)
    assert res["max_abs_qini_diff"] < 1e-6
    assert res["abs_auuc_diff_collapsed"] < 1e-9
    assert res["abs_qini_auc_score_diff"] < 1e-9
