"""Tests for SHAP CATE decomposition and raw-data subgroup uplift."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from uplift.explain import (
    ADDITIVITY_TOL,
    apply_bins,
    compare_extremes,
    fit_s_model,
    grouped_phi,
    make_bins,
    nudge_ties,
    rank_by_mean_abs,
    s_cate_shap,
    subgroup_uplift,
    t_cate_shap,
)


def synthetic(n: int = 6000, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Logit(Y) = -1 + 0.8*x1 (baseline) + T * 1.5 * x0: only x0 modifies the effect."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {"x0": rng.uniform(-1, 1, n), "x1": rng.normal(size=n), "x2": rng.normal(size=n)}
    )
    t = rng.integers(0, 2, n)
    logit = -1.0 + 0.8 * x["x1"] + t * 1.5 * x["x0"]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return x, t, y


def small_model(x: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> LGBMClassifier:
    model = LGBMClassifier(
        n_estimators=40, num_leaves=8, learning_rate=0.1, random_state=0, verbose=-1
    )
    return model.fit(x.assign(treatment=t), y)


def test_additivity_reconstructs_cate() -> None:
    x, t, y = synthetic(3000)
    model = small_model(x, t, y)
    res = s_cate_shap(model, x.iloc[:60], x.iloc[60:120])
    recon = res.base + res.phi.sum(axis=1).to_numpy()
    assert np.max(np.abs(recon - res.cate)) < ADDITIVITY_TOL
    assert res.max_error < ADDITIVITY_TOL
    assert list(res.phi.columns) == ["x0", "x1", "x2"]


def test_effect_modifier_ranks_first() -> None:
    x, t, y = synthetic(6000)
    model = fit_s_model(x, t, y)
    res = s_cate_shap(model, x.iloc[:100], x.iloc[100:400])
    ranking = rank_by_mean_abs(res.phi)
    assert ranking.index[0] == "x0"


def test_grouped_phi_sums_dummies() -> None:
    phi = pd.DataFrame(
        {"recency": [1.0, 2.0], "channel_Web": [0.5, 1.0], "channel_Phone": [0.25, 1.0]}
    )
    out = grouped_phi(phi)
    assert out["channel"].tolist() == [0.75, 2.0]
    assert out["recency"].tolist() == [1.0, 2.0]


def test_subgroup_uplift_matches_hand_computation() -> None:
    df = pd.DataFrame(
        {
            "g": ["a"] * 8 + ["b"] * 4,
            "treatment": [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0],
            "y": [1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0],
        }
    )
    tab = subgroup_uplift(df, df["g"], "y").set_index("group")
    # group a: treated 2/4 = 0.5, control 1/4 = 0.25 -> 0.25
    assert tab.loc["a", "uplift"] == pytest.approx(0.25)
    se_a = np.sqrt(0.5 * 0.5 / 4 + 0.25 * 0.75 / 4)
    assert tab.loc["a", "se"] == pytest.approx(se_a)
    assert tab.loc["a", "ci_low"] == pytest.approx(0.25 - 1.959964 * se_a, abs=1e-5)
    # group b: treated 1.0, control 0.0 -> 1.0, SE 0
    assert tab.loc["b", "uplift"] == pytest.approx(1.0)
    assert tab.loc["b", "n"] == 4
    cmp = compare_extremes(tab.reset_index())
    assert cmp["high_group"] == "b" and cmp["low_group"] == "a"


def test_bins_quantile_and_categorical() -> None:
    s = pd.Series(np.arange(100.0))
    edges = make_bins(s)
    assert edges is not None
    labels = apply_bins(s, edges)
    assert labels.nunique() == 5
    assert make_bins(pd.Series([0, 1] * 50)) is None


def tie_data(n: int = 4000, seed: int = 1) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Two-decimal feature values, so many rows sit exactly on LightGBM split thresholds."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"h": np.round(rng.gamma(2.0, 100.0, n), 2), "r": rng.integers(1, 13, n)})
    t = rng.integers(0, 2, n)
    p = 1 / (1 + np.exp(-(-2.0 + 0.004 * x["h"] + t * 0.3 * (x["r"] < 6))))
    return x.astype(float), t, (rng.uniform(size=n) < p).astype(int)


def test_tie_nudge_keeps_predictions_and_restores_additivity() -> None:
    x, t, y = tie_data()
    cfg = {"n_estimators": 60, "num_leaves": 16, "min_child_samples": 20, "verbose": -1}
    m1 = LGBMClassifier(random_state=0, **cfg).fit(x[t == 1], y[t == 1])
    m0 = LGBMClassifier(random_state=0, **cfg).fit(x[t == 0], y[t == 0])
    xe = x.iloc[:300]
    nudged, n, reverted, diff = nudge_ties(m1, xe)
    assert n > 0, "test data must contain values on thresholds"
    assert reverted == 0 and diff == 0.0
    assert (m1.predict_proba(nudged) == m1.predict_proba(xe)).all()
    # only tied entries change, and by a tiny relative amount
    changed = nudged.to_numpy() != xe.to_numpy()
    assert changed.any()
    rel = np.abs(nudged.to_numpy() - xe.to_numpy())[changed] / np.maximum(
        1.0, np.abs(xe.to_numpy()[changed])
    )
    assert rel.max() < 1e-5
    res = t_cate_shap(m1, m0, x.iloc[300:400], xe)
    assert res.n_nudged > 0
    assert res.max_error < ADDITIVITY_TOL
