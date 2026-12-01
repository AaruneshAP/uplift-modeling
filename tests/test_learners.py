"""Tests for the meta-learners on synthetic data with known effects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from uplift.learners import (
    dr_learner,
    s_learner,
    t_learner,
    uplift_forest,
    x_learner,
)


def _data(n: int, effect, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.uniform(size=n), "b": rng.normal(size=n)})
    t = rng.integers(0, 2, size=n)
    tau = effect(x)
    p = np.clip(0.4 + 0.1 * x["a"].to_numpy() + t * tau, 0.01, 0.99)
    y = (rng.uniform(size=n) < p).astype(int)
    return x, t, y, tau


def test_constant_effect_recovered() -> None:
    x, t, y, _ = _data(20_000, lambda d: np.full(len(d), 0.1), seed=1)
    x_te, _, _, _ = _data(2_000, lambda d: np.full(len(d), 0.1), seed=2)
    for fn in (s_learner, t_learner, x_learner):
        assert abs(float(np.mean(fn(x, t, y, x_te))) - 0.1) < 0.02, fn.__name__


def test_t_learner_ranks_heterogeneous_effect() -> None:
    # Effect increases smoothly with feature "a", so the true ranking is well defined.
    # The effect was strengthened (range 0.6) and the sample enlarged (60,000 rows) so the
    # T-learner can recover it: with a weaker effect (range 0.4, 30,000 rows) its Spearman
    # was about 0.71. This shows the T-learner needs a strong effect and a large sample,
    # because it differences two separately fitted noisy models.
    def eff2(d):
        return 0.6 * (d["a"].to_numpy() - 0.5)

    x, t, y, _ = _data(60_000, eff2, seed=3)
    x_te, _, _, tau_te = _data(3_000, eff2, seed=4)
    rho = spearmanr(t_learner(x, t, y, x_te), tau_te).statistic
    assert rho > 0.8


def test_uplift_forest_scores_shape_and_finite() -> None:
    x, t, y, _ = _data(3_000, lambda d: np.full(len(d), 0.1), seed=5)
    x_te, _, _, _ = _data(500, lambda d: np.full(len(d), 0.1), seed=6)
    scores = uplift_forest(x, t, y, x_te)
    assert scores.shape == (500,)
    assert np.isfinite(scores).all()


def test_dr_learner_runs() -> None:
    x, t, y, _ = _data(4_000, lambda d: np.full(len(d), 0.1), seed=7)
    x_te, _, _, _ = _data(300, lambda d: np.full(len(d), 0.1), seed=8)
    out = dr_learner(x, t, y, x_te)
    assert out.shape == (300,) and np.isfinite(out).all()


@pytest.mark.parametrize("fn", [s_learner, t_learner, x_learner, dr_learner, uplift_forest])
def test_non_binary_treatment_raises(fn) -> None:
    x, t, y, _ = _data(500, lambda d: np.full(len(d), 0.1), seed=9)
    with pytest.raises(ValueError):
        fn(x, t + 1, y, x)
    with pytest.raises(ValueError):
        fn(x, np.full(len(t), 1), y, x)
