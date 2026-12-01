"""Meta-learners for heterogeneous treatment effects (uplift).

Treatment is the single binary indicator (any email = 1, No E-Mail = 0), so every analysis
is intent-to-treat: Hillstrom has no flag for whether an email was actually opened.

All LightGBM models use fixed hyperparameters and no tuning. Randomization fixes the
propensity at the treated fraction of the training set (about 2/3), which every learner
that needs a propensity uses as a constant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from uplift.baselines import build_features

LGBM_PARAMS: dict[str, int | float] = {
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 300,
    "min_child_samples": 50,
    "random_state": 42,
}
FOREST_PARAMS: dict[str, int | str] = {
    "n_estimators": 200,
    "max_depth": 8,
    "min_samples_leaf": 100,
    "random_state": 42,
}
LEARNER_NAMES: tuple[str, ...] = (
    "S-learner",
    "T-learner",
    "X-learner",
    "DR-learner",
    "Uplift forest",
)


def _clf() -> LGBMClassifier:
    return LGBMClassifier(**LGBM_PARAMS, verbose=-1)


def _reg() -> LGBMRegressor:
    return LGBMRegressor(**LGBM_PARAMS, verbose=-1)


def check_binary_treatment(t: np.ndarray | pd.Series) -> np.ndarray:
    """Return treatment as an int array, raising ``ValueError`` unless it is binary 0/1.

    Both groups must be present.
    """
    arr = np.asarray(t)
    values = set(np.unique(arr).tolist())
    if not values <= {0, 1}:
        raise ValueError(f"Treatment must be binary 0/1, got values {sorted(values)}")
    if values != {0, 1}:
        raise ValueError("Both treated and control rows are required")
    return arr.astype(int)


def _prob1(model: LGBMClassifier, x: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def s_learner(x_tr: pd.DataFrame, t_tr: np.ndarray, y_tr: np.ndarray, x_te: pd.DataFrame):
    """S-learner: one classifier on all rows with treatment as a feature.

    CATE = P(Y=1 | X, T=1) - P(Y=1 | X, T=0). Because the treatment is just one feature,
    trees may split on it rarely, which shrinks the estimated effect toward 0.
    """
    t_tr = check_binary_treatment(t_tr)
    model = _clf().fit(x_tr.assign(treatment=t_tr), y_tr)
    return _prob1(model, x_te.assign(treatment=1)) - _prob1(model, x_te.assign(treatment=0))


def t_learner(x_tr: pd.DataFrame, t_tr: np.ndarray, y_tr: np.ndarray, x_te: pd.DataFrame):
    """T-learner: separate classifiers on treated and control rows.

    CATE = P(Y=1 | X, T=1) - P(Y=1 | X, T=0), each from its own model.
    """
    t_tr = check_binary_treatment(t_tr)
    m1 = _clf().fit(x_tr[t_tr == 1], y_tr[t_tr == 1])
    m0 = _clf().fit(x_tr[t_tr == 0], y_tr[t_tr == 0])
    return _prob1(m1, x_te) - _prob1(m0, x_te)


def x_learner(x_tr: pd.DataFrame, t_tr: np.ndarray, y_tr: np.ndarray, x_te: pd.DataFrame):
    """X-learner (Kunzel et al.), implemented by hand.

    Stage 1: T-learner outcome models mu1 (treated) and mu0 (control), as probabilities.
    Imputed effects: D1 = Y - mu0(X) on treated rows; D0 = mu1(X) - Y on control rows.
    Stage 2: regress D1 on X (tau1) and D0 on X (tau0) with LightGBM regressors.
    Combination: tau(x) = g * tau0(x) + (1 - g) * tau1(x), where g is the propensity.
    The propensity is the constant treated fraction of the training set (randomization
    fixes it), so g is about 2/3: tau0 (control-based) gets weight g, tau1 gets 1 - g.
    """
    t_tr = check_binary_treatment(t_tr)
    y_tr = np.asarray(y_tr, dtype=float)
    treated, control = t_tr == 1, t_tr == 0
    m1 = _clf().fit(x_tr[treated], y_tr[treated])
    m0 = _clf().fit(x_tr[control], y_tr[control])
    d1 = y_tr[treated] - _prob1(m0, x_tr[treated])
    d0 = _prob1(m1, x_tr[control]) - y_tr[control]
    tau1 = _reg().fit(x_tr[treated], d1)
    tau0 = _reg().fit(x_tr[control], d0)
    g = float(t_tr.mean())
    return g * tau0.predict(x_te) + (1.0 - g) * tau1.predict(x_te)


def dr_learner(x_tr: pd.DataFrame, t_tr: np.ndarray, y_tr: np.ndarray, x_te: pd.DataFrame):
    """Doubly-robust learner via ``econml.dr.DRLearner`` with cross-fitting (cv=5).

    Outcome models E[Y | X, T] are LightGBM classifiers; the final stage regresses the
    doubly-robust pseudo-outcome on X with a LightGBM regressor. The propensity model is a
    ``DummyClassifier(strategy="prior")``, i.e. the constant randomization fraction of
    treated rows in each training fold, since propensity is known and fixed by design.
    """
    from econml.dr import DRLearner
    from sklearn.dummy import DummyClassifier

    t_tr = check_binary_treatment(t_tr)
    est = DRLearner(
        model_propensity=DummyClassifier(strategy="prior"),
        model_regression=_clf(),
        model_final=_reg(),
        discrete_outcome=True,
        cv=5,
        random_state=42,
    )
    est.fit(np.asarray(y_tr), np.asarray(t_tr), X=x_tr)
    return np.asarray(est.effect(x_te)).ravel()


def uplift_forest(x_tr: pd.DataFrame, t_tr: np.ndarray, y_tr: np.ndarray, x_te: pd.DataFrame):
    """Uplift random forest from causalml (KL divergence splitting criterion).

    scikit-uplift 0.5.1 has no uplift forest, so ``causalml.inference.tree.
    UpliftRandomForestClassifier`` is used. Only its uplift score (predicted treated minus
    control probability) is used for ranking.
    """
    from causalml.inference.tree import UpliftRandomForestClassifier

    t_tr = check_binary_treatment(t_tr)
    model = UpliftRandomForestClassifier(
        control_name="control", evaluationFunction="KL", n_jobs=1, **FOREST_PARAMS
    )
    labels = np.where(t_tr == 1, "treatment", "control")
    model.fit(x_tr.to_numpy(), labels, np.asarray(y_tr))
    return np.asarray(model.predict(x_te.to_numpy())).ravel()


LEARNERS = {
    "S-learner": s_learner,
    "T-learner": t_learner,
    "X-learner": x_learner,
    "DR-learner": dr_learner,
    "Uplift forest": uplift_forest,
}


def control_only_propensity(
    x_tr: pd.DataFrame, t_tr: np.ndarray, y_tr: np.ndarray, x_te: pd.DataFrame
) -> np.ndarray:
    """P(Y=1 | X) from a classifier trained on control rows only (no-email baseline)."""
    t_tr = check_binary_treatment(t_tr)
    return _prob1(_clf().fit(x_tr[t_tr == 0], np.asarray(y_tr)[t_tr == 0]), x_te)


def make_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Phase 2 covariate matrices, with test columns aligned to the training columns."""
    x_tr = build_features(train)
    return x_tr, build_features(test, list(x_tr.columns))
