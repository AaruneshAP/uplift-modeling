"""Tests for feature-matrix parity and the FastAPI scoring service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from uplift.api import ScoreRequest, app
from uplift.baselines import build_features
from uplift.features import build_feature_matrix
from uplift.learners import s_learner
from uplift.registry import fit_s_learner_classifier


def _make_synthetic_split(n_train: int = 240, n_test: int = 20, seed: int = 17):
    rng = np.random.default_rng(seed)

    def _frame(n: int) -> pd.DataFrame:
        t = rng.integers(0, 2, size=n)
        recency = rng.integers(1, 13, size=n)
        history = rng.uniform(15.0, 450.0, size=n)
        mens = rng.integers(0, 2, size=n)
        womens = rng.integers(0, 2, size=n)
        newbie = rng.integers(0, 2, size=n)
        zip_code = rng.choice(["Rural", "Surburban", "Urban"], size=n)
        channel = rng.choice(["Phone", "Web", "Multichannel"], size=n)
        logits = -0.3 + 0.8 * t - 0.1 * recency + 0.002 * history + 0.5 * t * mens
        prob = 1.0 / (1.0 + np.exp(-logits))
        y = rng.binomial(1, prob)
        return pd.DataFrame(
            {
                "recency": recency,
                "history": history,
                "mens": mens,
                "womens": womens,
                "newbie": newbie,
                "zip_code": zip_code,
                "channel": channel,
                "treatment": t,
                "conversion": y,
                "visit": y,
            }
        )

    return _frame(n_train), _frame(n_test)


def _export_synthetic_models(model_dir: Path, train: pd.DataFrame) -> None:
    x_tr = build_feature_matrix(train)
    t_tr = train["treatment"].to_numpy()
    for target in ("conversion", "visit"):
        clf, cols = fit_s_learner_classifier(x_tr, t_tr, train[target].to_numpy())
        t_dir = model_dir / target
        t_dir.mkdir(parents=True, exist_ok=True)
        clf.booster_.save_model(str(t_dir / "model.txt"))
        (t_dir / "feature_columns.json").write_text(json.dumps(cols), encoding="utf-8")
        (t_dir / "metadata.json").write_text(
            json.dumps({"target": target, "version": "test-1"}), encoding="utf-8"
        )


def _row_to_payload(row: pd.Series, target: str = "conversion") -> dict[str, object]:
    return {
        "target": target,
        "recency": int(row["recency"]),
        "history": float(row["history"]),
        "mens": int(row["mens"]),
        "womens": int(row["womens"]),
        "newbie": int(row["newbie"]),
        "zip_code": str(row["zip_code"]),
        "channel": str(row["channel"]),
    }


@pytest.fixture()
def synthetic_api_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export synthetic S-learner boosters to tmp_path and point MODEL_DIR at it."""
    train, test = _make_synthetic_split(n_train=240, n_test=20, seed=23)
    _export_synthetic_models(tmp_path, train)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    return train, test


def test_build_feature_matrix_matches_phase2_build_features() -> None:
    """Shared pandas feature builder reproduces Phase 2 build_features exactly."""
    train, test = _make_synthetic_split(n_train=30, n_test=10)
    expected_tr = build_features(train)
    actual_tr = build_feature_matrix(train)
    pd.testing.assert_frame_equal(actual_tr, expected_tr)

    expected_te = build_features(test, list(expected_tr.columns))
    actual_te = build_feature_matrix(test, list(actual_tr.columns))
    pd.testing.assert_frame_equal(actual_te, expected_te)


def test_health_returns_ok(synthetic_api_setup: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """GET /health returns 200 ok with both target models loaded."""
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert set(resp.json()["loaded_targets"]) == {"conversion", "visit"}


def test_score_valid_payload(synthetic_api_setup: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """POST /score returns valid probabilities and cate = p_treated - p_control."""
    _, test = synthetic_api_setup
    payload = _row_to_payload(test.iloc[0], target="conversion")
    with TestClient(app) as client:
        resp = client.post("/score", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["target"] == "conversion"
        assert body["model_version"] == "test-1"
        assert body["cate"] == pytest.approx(body["p_treated"] - body["p_control"], abs=1e-12)


def test_score_returns_422_for_bad_zip_code(
    synthetic_api_setup: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """POST /score rejects non-Hillstrom zip_code spelling with 422."""
    _, test = synthetic_api_setup
    bad_payload = {**_row_to_payload(test.iloc[0]), "zip_code": "Suburban"}
    with TestClient(app) as client:
        assert client.post("/score", json=bad_payload).status_code == 422


def test_score_returns_422_for_recency_out_of_range(
    synthetic_api_setup: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """POST /score rejects recency outside [1, 12] with 422."""
    _, test = synthetic_api_setup
    base = _row_to_payload(test.iloc[0])
    with TestClient(app) as client:
        assert client.post("/score", json={**base, "recency": 0}).status_code == 422
        assert client.post("/score", json={**base, "recency": 13}).status_code == 422


def test_score_returns_422_for_negative_and_non_finite_history(
    synthetic_api_setup: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """POST /score rejects history=-1 with 422; schema rejects Infinity/NaN.

    Note: sending raw ``"history": Infinity`` / ``"history": NaN`` via TestClient
    triggers Pydantic's ``finite_number`` RequestValidationError, whose default
    FastAPI JSONResponse error serializer calls ``json.dumps(..., allow_nan=False)``
    on ``{"input": inf}`` and raises ValueError before returning 422. HTTP 422
    is therefore verified with ``history=-1``, while ``allow_inf_nan=False`` is
    verified directly on ``ScoreRequest.model_validate_json``.
    """
    _, test = synthetic_api_setup
    base = _row_to_payload(test.iloc[0])
    with TestClient(app) as client:
        assert client.post("/score", json={**base, "history": -1}).status_code == 422

    del base["history"]
    prefix = json.dumps(base)[:-1]
    for literal in ("Infinity", "NaN"):
        with pytest.raises(ValidationError):
            ScoreRequest.model_validate_json(f'{prefix}, "history": {literal}}}')


def test_api_vs_offline_s_learner_20_row_parity(
    synthetic_api_setup: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """API CATE matches offline learners.s_learner across 20 rows within 1e-9."""
    train, test = synthetic_api_setup
    x_tr = build_feature_matrix(train)
    x_te = build_feature_matrix(test, columns=list(x_tr.columns))
    offline_conv = s_learner(
        x_tr, train["treatment"].to_numpy(), train["conversion"].to_numpy(), x_te
    )

    with TestClient(app) as client:
        api_cates = []
        for _, row in test.iterrows():
            resp = client.post("/score", json=_row_to_payload(row, target="conversion"))
            assert resp.status_code == 200
            api_cates.append(resp.json()["cate"])

    max_diff = float(np.max(np.abs(np.asarray(api_cates) - offline_conv)))
    assert max_diff <= 1e-9, f"Train/serve CATE parity diff {max_diff} exceeds 1e-9"
