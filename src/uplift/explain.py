"""SHAP explanations of meta-learner CATEs, plus raw-data subgroup uplift checks.

SHAP explains the fitted model, not the world. Every explanation here is therefore paired
with a model-free subgroup uplift (treated rate minus control rate) from the randomized data.

CATE decomposition (probability space). For a model f(X, T) the CATE is
f(X, T=1) - f(X, T=0). With interventional TreeExplainers whose background rows have T fixed
at 1 (respectively 0), SHAP is additive per feature in probability space, so

    CATE(x) = (E_bg f(bg, 1) - E_bg f(bg, 0)) + sum_j [phi_j(x; T=1) - phi_j(x; T=0)].

The first term is the "baseline difference" (mean CATE on the background). The treatment
column is constant in both the background and the explained rows, so its SHAP value is 0.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from scipy.stats import norm

from uplift.baselines import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from uplift.learners import _clf, check_binary_treatment

SHAP_SEED: int = 42
N_BACKGROUND: int = 500
N_EXPLAIN: int = 3000
N_BINS: int = 5
ADDITIVITY_TOL: float = 1e-6
TREATMENT_COL: str = "treatment"
RAW_FEATURES: tuple[str, ...] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)


@dataclass(frozen=True)
class CateShap:
    """Per-feature SHAP decomposition of a CATE.

    Attributes:
        phi: Per-column SHAP differences, shape ``(n_rows, n_columns)``.
        base: Baseline difference (mean background CATE), a scalar.
        cate: Predicted CATE from the model for the explained rows.
        max_error: ``max |base + phi.sum(1) - cate|``.
        n_nudged: Number of (row, model) evaluations whose inputs were tie-nudged.
        nudge_pred_diff: Max |predict_proba(nudged) - predict_proba(original)| over rows
            that kept the nudge (must be 0).
        n_nudge_reverted: Rows whose nudge was discarded because it changed a prediction.
    """

    phi: pd.DataFrame
    base: float
    cate: np.ndarray
    max_error: float
    n_nudged: int = 0
    nudge_pred_diff: float = 0.0
    n_nudge_reverted: int = 0


def fit_s_model(x_tr: pd.DataFrame, t_tr: np.ndarray, y_tr: np.ndarray):
    """Fit the headline S-learner's classifier (identical recipe to ``learners.s_learner``)."""
    t_tr = check_binary_treatment(t_tr)
    return _clf().fit(x_tr.assign(**{TREATMENT_COL: t_tr}), y_tr)


def fit_t_models(x_tr: pd.DataFrame, t_tr: np.ndarray, y_tr: np.ndarray):
    """Fit the T-learner's treated and control classifiers (same recipe as ``t_learner``)."""
    t_tr = check_binary_treatment(t_tr)
    y_tr = np.asarray(y_tr)
    m1 = _clf().fit(x_tr[t_tr == 1], y_tr[t_tr == 1])
    m0 = _clf().fit(x_tr[t_tr == 0], y_tr[t_tr == 0])
    return m1, m0


TIE_RTOL: float = 1e-9  # a value this close to a threshold counts as sitting on it
NUDGE_RTOL: float = 1e-6  # relative step; 1e-9 was tested and does not restore additivity


def _split_thresholds(model) -> dict[int, np.ndarray]:
    """Unique split thresholds per feature index of a fitted LightGBM classifier."""
    found: dict[int, set[float]] = {}

    def walk(node: dict) -> None:
        if "split_feature" in node:
            found.setdefault(node["split_feature"], set()).add(float(node["threshold"]))
            walk(node["left_child"])
            walk(node["right_child"])

    for tree in model.booster_.dump_model()["tree_info"]:
        walk(tree["tree_structure"])
    return {f: np.array(sorted(v)) for f, v in found.items()}


def _predict(model, frame: pd.DataFrame, arms: tuple[int, ...] | None) -> np.ndarray:
    """P(Y=1) per row; for an S-learner, one column per treatment value in ``arms``."""
    if arms is None:
        return model.predict_proba(frame)[:, [1]]
    cols = [model.predict_proba(frame.assign(**{TREATMENT_COL: a}))[:, 1] for a in arms]
    return np.column_stack(cols)


def nudge_ties(
    model,
    x: pd.DataFrame,
    rtol: float = TIE_RTOL,
    nudge: float = NUDGE_RTOL,
    arms: tuple[int, ...] | None = None,
) -> tuple[pd.DataFrame, int, int, float]:
    """Move feature values that sit on a split threshold just to the side LightGBM routes them.

    LightGBM routes ``x <= t`` left. Rows whose value is within ``rtol`` (relative to
    ``max(|x|, |t|)``) of a threshold are nudged by ``nudge * max(1, |x|)`` (1e-6): down if
    ``x <= t``, up if ``x > t``, so LightGBM's routing and predictions are unchanged. In the
    Hillstrom check, shap's additivity broke only on rows with such ties (errors up to 3e-2)
    even though shap's inputs and thresholds are float64. A 1e-9 nudge did not fix them and a
    1e-6 nudge did, so shap routes values within about 1e-6 of a threshold differently from
    LightGBM's ``predict_proba``. Only those entries are nudged, and a row's nudge is kept
    only if its predictions are bit-identical.

    A row's nudge is kept only if ``predict_proba`` is unchanged for that row; otherwise the
    row is reverted to its original values. For an S-learner pass ``arms=(0, 1)`` and ``x``
    without the treatment column; both treatment values are checked.

    Returns:
        ``(x_nudged, n_rows_nudged, n_rows_reverted, max_pred_diff_on_kept_rows)``.
    """
    values = x.to_numpy(dtype=float).copy()
    orig = values.copy()
    cols = list(x.columns)
    touched = np.zeros(len(values), dtype=bool)
    for f, th in _split_thresholds(model).items():
        if f >= len(cols):
            continue
        col = values[:, f]
        pos = np.searchsorted(th, col)
        for off in (-1, 0):
            t = th[np.clip(pos + off, 0, len(th) - 1)]
            tie = (np.abs(col - t) <= rtol * np.maximum(np.abs(col), np.abs(t))) & (t != 0.0)
            if tie.any():
                step = nudge * np.maximum(1.0, np.abs(col[tie]))
                col[tie] = np.where(col[tie] <= t[tie], col[tie] - step, col[tie] + step)
                touched |= tie
    if not touched.any():
        return x, 0, 0, 0.0
    before = _predict(model, pd.DataFrame(orig, columns=cols, index=x.index), arms)
    after = _predict(model, pd.DataFrame(values, columns=cols, index=x.index), arms)
    changed = (before != after).any(axis=1)
    reverted = touched & changed
    values[reverted] = orig[reverted]
    kept = touched & ~reverted
    diff = float(np.abs(before - after).max(axis=1)[kept].max()) if kept.any() else 0.0
    out = pd.DataFrame(values, columns=cols, index=x.index)
    return out, int(kept.sum()), int(reverted.sum()), diff


def _prob_shap(model, background: pd.DataFrame, x: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Interventional probability-space SHAP values and expected value for a binary model."""
    with contextlib.redirect_stderr(io.StringIO()):  # silence shap's tqdm progress bars
        explainer = shap.TreeExplainer(
            model,
            data=background,
            feature_perturbation="interventional",
            model_output="probability",
        )
        values = np.asarray(explainer.shap_values(x, check_additivity=False))
    if values.ndim == 3:  # (n, features, classes) in some versions
        values = values[:, :, 1]
    ev = np.atleast_1d(np.asarray(explainer.expected_value, dtype=float)).ravel()
    return values, float(ev[-1])


def _finish(
    phi1: np.ndarray, ev1: float, phi0: np.ndarray, ev0: float, cate: np.ndarray, cols
) -> CateShap:
    phi = phi1 - phi0
    base = ev1 - ev0
    err = float(np.max(np.abs(base + phi.sum(axis=1) - cate)))
    return CateShap(pd.DataFrame(phi, columns=list(cols)), base, cate, err)


def s_cate_shap(model, x_bg: pd.DataFrame, x_eval: pd.DataFrame) -> CateShap:
    """SHAP decomposition of an S-learner CATE, in probability space.

    Args:
        model: Classifier fitted on ``[X, treatment]`` (treatment column named ``treatment``).
        x_bg: Background covariates (without treatment).
        x_eval: Rows to explain (without treatment).
    """
    cols = list(x_eval.columns)
    x_eval, n_nudged, n_rev, pdiff = nudge_ties(model, x_eval, arms=(0, 1))
    x_bg, nb, rb, db = nudge_ties(model, x_bg, arms=(0, 1))  # background ties route wrongly too
    n_nudged, n_rev, pdiff = n_nudged + nb, n_rev + rb, max(pdiff, db)
    bg1, bg0 = x_bg.assign(**{TREATMENT_COL: 1}), x_bg.assign(**{TREATMENT_COL: 0})
    e1, e0 = x_eval.assign(**{TREATMENT_COL: 1}), x_eval.assign(**{TREATMENT_COL: 0})
    phi1, ev1 = _prob_shap(model, bg1, e1)
    phi0, ev0 = _prob_shap(model, bg0, e0)
    cate = model.predict_proba(e1)[:, 1] - model.predict_proba(e0)[:, 1]
    # Treatment is the last column; it is constant in rows and background, so its SHAP is 0.
    t_idx = list(e1.columns).index(TREATMENT_COL)
    keep = [i for i in range(e1.shape[1]) if i != t_idx]
    res = _finish(phi1[:, keep], ev1, phi0[:, keep], ev0, cate, cols)
    return CateShap(res.phi, res.base, res.cate, res.max_error, n_nudged, pdiff, n_rev)


def t_cate_shap(m1, m0, x_bg: pd.DataFrame, x_eval: pd.DataFrame) -> CateShap:
    """SHAP decomposition of a T-learner CATE: SHAP(m1) - SHAP(m0), probability space."""
    x1, n1, r1, d1 = nudge_ties(m1, x_eval)
    x0, n0, r0, d0 = nudge_ties(m0, x_eval)
    b1, nb1, rb1, db1 = nudge_ties(m1, x_bg)  # background ties route wrongly too
    b0, nb0, rb0, db0 = nudge_ties(m0, x_bg)
    phi1, ev1 = _prob_shap(m1, b1, x1)
    phi0, ev0 = _prob_shap(m0, b0, x0)
    cate = m1.predict_proba(x1)[:, 1] - m0.predict_proba(x0)[:, 1]
    res = _finish(phi1, ev1, phi0, ev0, cate, x_eval.columns)
    return CateShap(
        res.phi,
        res.base,
        res.cate,
        res.max_error,
        n1 + n0 + nb1 + nb0,
        max(d1, d0, db1, db0),
        r1 + r0 + rb1 + rb0,
    )


def group_columns(columns: list[str], raw_features: tuple[str, ...] = RAW_FEATURES) -> dict:
    """Map each raw feature to its (one-hot) matrix columns, e.g. channel -> channel_*."""
    groups: dict[str, list[str]] = {}
    for raw in raw_features:
        members = [c for c in columns if c == raw or c.startswith(f"{raw}_")]
        if members:
            groups[raw] = members
    return groups


def grouped_phi(phi: pd.DataFrame, raw_features: tuple[str, ...] = RAW_FEATURES) -> pd.DataFrame:
    """Sum SHAP values over one-hot columns, giving one additive column per raw feature."""
    groups = group_columns(list(phi.columns), raw_features)
    return pd.DataFrame({raw: phi[cols].sum(axis=1) for raw, cols in groups.items()})


def rank_by_mean_abs(phi: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per column, sorted descending."""
    return phi.abs().mean().sort_values(ascending=False)


def sample_rows(df: pd.DataFrame, n: int, seed: int = SHAP_SEED) -> pd.DataFrame:
    """Random sample of ``n`` rows (or all rows if fewer), keeping the original index."""
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed).sort_index()


# --------------------------------------------------------------------------------------
# Raw-data subgroup uplift
# --------------------------------------------------------------------------------------


def make_bins(series: pd.Series, n_bins: int = N_BINS) -> np.ndarray | None:
    """Quantile bin edges for a continuous feature, or ``None`` for a categorical one.

    Features with at most ``n_bins`` distinct values (binary flags, strings) are treated as
    categories. Duplicate quantile edges are dropped, so fewer than ``n_bins`` bins can result.
    """
    if series.dtype == object or str(series.dtype) in ("string", "category"):
        return None
    if series.nunique() <= n_bins:
        return None
    _, edges = pd.qcut(series, q=n_bins, retbins=True, duplicates="drop")
    edges = np.asarray(edges, dtype=float)
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def apply_bins(series: pd.Series, edges: np.ndarray | None) -> pd.Series:
    """Assign rows to bins (labelled strings) given edges from ``make_bins``."""
    if edges is None:
        return series.astype(str)
    cut = pd.cut(series, bins=edges, include_lowest=True)
    return cut.astype(str)


def bin_labels(series: pd.Series, edges: np.ndarray | None) -> list[str]:
    """Ordered bin labels for plotting."""
    if edges is None:
        return sorted(series.astype(str).unique())
    cats = pd.cut(series, bins=edges, include_lowest=True).cat.categories
    return [str(c) for c in cats]


def subgroup_uplift(
    df: pd.DataFrame,
    group: pd.Series,
    target: str,
    treatment: str = TREATMENT_COL,
    level: float = 0.95,
) -> pd.DataFrame:
    """Raw-data uplift per group: treated rate - control rate, with a Wald CI.

    SE = sqrt(p1(1-p1)/n1 + p0(1-p0)/n0). Intent-to-treat: ``treatment`` is the assigned arm.
    """
    z = float(norm.ppf(0.5 + level / 2))
    rows = []
    for g, idx in df.groupby(group.reindex(df.index), observed=True).groups.items():
        sub = df.loc[idx]
        t = sub[treatment].to_numpy() == 1
        y = sub[target].to_numpy(dtype=float)
        n1, n0 = int(t.sum()), int((~t).sum())
        p1 = y[t].mean() if n1 else np.nan
        p0 = y[~t].mean() if n0 else np.nan
        se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0) if n1 and n0 else np.nan
        up = p1 - p0
        rows.append(
            {
                "group": str(g),
                "n": n1 + n0,
                "n_treated": n1,
                "n_control": n0,
                "rate_treated": p1,
                "rate_control": p0,
                "uplift": up,
                "se": se,
                "ci_low": up - z * se,
                "ci_high": up + z * se,
            }
        )
    return pd.DataFrame(rows)


def mean_by_group(values: np.ndarray, group: pd.Series) -> pd.Series:
    """Mean of ``values`` per group label."""
    return pd.Series(np.asarray(values), index=group.index).groupby(group).mean()


def compare_extremes(tab: pd.DataFrame, level: float = 0.95) -> dict:
    """Compare the highest and lowest raw-uplift groups with a Wald test on their difference.

    The extremes are chosen from the same data, so the comparison is optimistic (a max-min of
    noisy estimates); it is a screen, not a corrected test.
    """
    z = float(norm.ppf(0.5 + level / 2))
    hi, lo = tab.loc[tab["uplift"].idxmax()], tab.loc[tab["uplift"].idxmin()]
    diff = float(hi["uplift"] - lo["uplift"])
    se = float(np.hypot(hi["se"], lo["se"]))
    return {
        "high_group": hi["group"],
        "low_group": lo["group"],
        "diff": diff,
        "ci_low": diff - z * se,
        "ci_high": diff + z * se,
        "significant": bool(diff - z * se > 0),
    }
