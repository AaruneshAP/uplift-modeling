"""Response-model baseline: the "wrong approach" a marketer would typically use.

The response model is trained on TREATED rows only and predicts the probability of the
outcome (conversion or visit) given covariates. Test rows are then ranked by that
probability.

The flaw: this is a ranking by baseline propensity to respond while emailed, not by the
causal effect of the email. It scores highly the customers who are likely to convert
regardless, so it can spend the budget on people who would have converted anyway
("sure things"), and it is blind to people the email barely moves or even harms.
High response probability and high uplift are different quantities.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

NUMERIC_FEATURES: tuple[str, ...] = ("recency", "history", "mens", "womens", "newbie")
CATEGORICAL_FEATURES: tuple[str, ...] = ("zip_code", "channel")
MODEL_SEED: int = 42


def build_features(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Build the covariate matrix (numeric + one-hot zip_code and channel; never the arm).

    Args:
        df: Experiment frame.
        columns: If given, reindex to these columns (fill missing dummies with 0) so test
            features line up with the training matrix.
    """
    numeric = df.loc[:, list(NUMERIC_FEATURES)].astype(float)
    dummies = pd.get_dummies(df[list(CATEGORICAL_FEATURES)].astype(str), dtype=float)
    features = pd.concat([numeric, dummies], axis=1)
    if columns is not None:
        features = features.reindex(columns=columns, fill_value=0.0)
    return features


def fit_response_model(
    train: pd.DataFrame, target: str, seed: int = MODEL_SEED
) -> tuple[HistGradientBoostingClassifier, list[str]]:
    """Fit the response model on treated training rows only.

    Returns:
        The fitted classifier and the feature column order used to fit it.
    """
    treated = train.loc[train["treatment"] == 1]
    x_train = build_features(treated)
    model = HistGradientBoostingClassifier(random_state=seed)
    model.fit(x_train, treated[target].to_numpy())
    return model, list(x_train.columns)


def score_response(
    model: HistGradientBoostingClassifier, columns: list[str], df: pd.DataFrame
) -> pd.Series:
    """Score every row (treated or not) with P(outcome=1); higher means ranked earlier."""
    proba = model.predict_proba(build_features(df, columns))[:, 1]
    return pd.Series(proba, index=df.index, name="score")
