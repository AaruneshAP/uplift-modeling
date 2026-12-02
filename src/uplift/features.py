"""Shared feature-matrix construction for training and serving (pandas-only)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

NUMERIC_FEATURES: tuple[str, ...] = ("recency", "history", "mens", "womens", "newbie")
CATEGORICAL_FEATURES: tuple[str, ...] = ("zip_code", "channel")


def build_feature_matrix(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build the Phase 2 covariate matrix (numeric + one-hot zip_code and channel).

    Implemented with pandas only so the serving container does not require scikit-learn.
    Column order and dtype match ``uplift.baselines.build_features``.

    Args:
        df: Input DataFrame containing numeric and categorical covariate columns.
        columns: Optional target column order; missing dummy columns are filled with ``0.0``.

    Returns:
        Float-typed covariate DataFrame.
    """
    numeric = df.loc[:, list(NUMERIC_FEATURES)].astype(float)
    dummies = pd.get_dummies(df[list(CATEGORICAL_FEATURES)].astype(str), dtype=float)
    features = pd.concat([numeric, dummies], axis=1)
    if columns is not None:
        features = features.reindex(columns=list(columns), fill_value=0.0)
    return features


def build_s_learner_serving_pair(
    payload: Mapping[str, object],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Build a 2-row DataFrame (treatment=1 then treatment=0) in exact ``feature_columns`` order.

    Args:
        payload: Validated customer feature dictionary.
        feature_columns: Exact column list used when fitting the S-learner booster,
            including ``"treatment"``.

    Returns:
        Two-row DataFrame ready for ``lightgbm.Booster.predict``.
    """
    covariate_cols = [col for col in feature_columns if col != "treatment"]
    base = build_feature_matrix(pd.DataFrame([dict(payload)]), columns=covariate_cols)
    treated_row = base.assign(treatment=1.0)[list(feature_columns)]
    control_row = base.assign(treatment=0.0)[list(feature_columns)]
    return pd.concat([treated_row, control_row], ignore_index=True)
