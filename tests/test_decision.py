"""Tests for the targeting-decision module (profit estimator, cross-fitting, k selection)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from uplift.decision import (
    FRACTIONS,
    LabeledScores,
    bootstrap_profits,
    choose_k,
    cross_fit_scores,
    incremental_profit,
    profit_curve,
)


def _synthetic(n: int = 4000, effect: float = 1.0, seed: int = 0):
    """Spend = 2 + effect * treatment (no noise) so every quantity is known by hand."""
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 2, size=n)
    spend = 2.0 + effect * t
    scores = rng.normal(size=n)
    arms = np.where(t == 1, "email", "none")
    return spend, t, scores, arms


def test_profit_estimator_matches_hand_computation() -> None:
    # 3 treated (spend 10, 20, 30; mean 20), 2 control (spend 4, 6; mean 5), n_S = 5.
    spend = np.array([10.0, 20.0, 30.0, 4.0, 6.0])
    t = np.array([1, 1, 1, 0, 0])
    # 5 * (0.5 * (20 - 5) - 0.2) = 5 * 7.3 = 36.5
    assert incremental_profit(spend, t, margin=0.5, cost=0.2) == pytest.approx(36.5)


def test_profit_estimator_nan_without_both_arms() -> None:
    assert np.isnan(incremental_profit(np.array([1.0, 2.0]), np.array([1, 1]), 0.5, 0.1))
    assert np.isnan(incremental_profit(np.array([1.0, 2.0]), np.array([0, 0]), 0.5, 0.1))


def test_profit_curve_known_effect_and_cost() -> None:
    spend, t, scores, _ = _synthetic(effect=1.0)
    margin, cost = 0.5, 0.1
    curve = profit_curve(spend, t, scores, margin, cost)
    # Effect is exactly 1.0 in every subset with both arms, so profit per customer is
    # margin * 1.0 - cost = 0.4, i.e. 400 per 1,000 customers at k = 100%, and k * 400 at k.
    assert curve[-1] == pytest.approx(400.0)
    assert curve[49] == pytest.approx(0.5 * 400.0)
    # The curve at k agrees with the point estimator on the same top-k rows.
    order = np.argsort(scores, kind="mergesort")[::-1][: int(0.3 * len(spend))]
    expected = incremental_profit(spend[order], t[order], margin, cost) / len(spend) * 1000
    assert curve[29] == pytest.approx(expected)


def test_profit_curve_excludes_undefined_prefix() -> None:
    # Top-ranked rows are all treated, so small prefixes have no control rows -> NaN.
    spend = np.array([5.0, 5.0, 5.0, 1.0, 1.0, 1.0])
    t = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([6, 5, 4, 3, 2, 1.0])
    curve = profit_curve(spend, t, scores, 0.5, 0.0, fractions=np.array([0.5, 1.0]))
    assert np.isnan(curve[0])
    assert not np.isnan(curve[1])


def test_oof_every_row_scored_once_and_never_by_a_model_that_saw_it() -> None:
    n = 1000
    rng = np.random.default_rng(1)
    arms = rng.choice(["a", "b", "c"], size=n, p=[0.2, 0.4, 0.4])
    seen: list[tuple[np.ndarray, np.ndarray]] = []

    def fit_score(tr: np.ndarray, te: np.ndarray) -> np.ndarray:
        seen.append((tr, te))
        return te.astype(float)  # score = row position, so we can check alignment

    oof, fold_id = cross_fit_scores(fit_score, arms, n_folds=5, seed=42)
    assert len(seen) == 5
    held_out = np.concatenate([te for _, te in seen])
    assert sorted(held_out.tolist()) == list(range(n))  # exactly once each
    for tr, te in seen:
        assert np.intersect1d(tr, te).size == 0  # no row in both fit and score sets
        assert len(tr) + len(te) == n
    assert not np.isnan(oof).any()
    assert np.array_equal(oof, np.arange(n, dtype=float))
    assert (fold_id >= 0).all()
    # Arm-stratified: each held-out fold has close to the overall arm shares.
    for _, te in seen:
        for arm in ("a", "b", "c"):
            assert abs((arms[te] == arm).mean() - (arms == arm).mean()) < 0.02


def test_choose_k_takes_no_test_data() -> None:
    params = inspect.signature(choose_k).parameters
    assert not any("test" in p for p in params)
    spend, t, scores, _ = _synthetic()
    with pytest.raises(ValueError, match="train"):
        choose_k(LabeledScores(scores, spend, t, split="test"), 0.5, 0.05)
    # The train-tagged version works.
    assert choose_k(LabeledScores(scores, spend, t, split="train"), 0.5, 0.05).k_star > 0


def test_cost_above_weighted_effect_gives_k_star_zero() -> None:
    spend, t, scores, _ = _synthetic(effect=1.0)
    # margin * effect = 0.5 < cost = 0.6, so every prefix loses money.
    res = choose_k(LabeledScores(scores, spend, t, split="train"), margin=0.5, cost=0.6)
    assert res.k_star == 0.0
    assert res.profit_at_k_star == 0.0


def test_choose_k_picks_everyone_when_effect_is_homogeneous_and_profitable() -> None:
    spend, t, scores, _ = _synthetic(effect=1.0)
    res = choose_k(LabeledScores(scores, spend, t, split="train"), margin=0.5, cost=0.1)
    # Profit grows linearly in k, so the full population wins (up to its noise-free tie).
    assert res.k_star == FRACTIONS[-1]


def test_bootstrap_profits_known_values_and_pairing() -> None:
    spend, t, scores, arms = _synthetic(n=2000, effect=1.0)
    reqs = [
        ("all", "m", 1.0, 0.5, 0.1),
        ("none", "m", 0.0, 0.5, 0.1),
        ("half", "m", 0.5, 0.5, 0.1),
    ]
    points, draws, ate = bootstrap_profits(spend, t, arms, {"m": scores}, reqs, n_boot=20)
    assert points["all"] == pytest.approx(400.0)
    assert points["none"] == 0.0
    assert np.allclose(draws["none"], 0.0)
    assert np.allclose(draws["all"], 400.0)  # noise-free effect -> no sampling variability
    assert np.allclose(ate, 1.0)
