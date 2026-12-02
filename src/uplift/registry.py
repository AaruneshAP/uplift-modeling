"""MLflow experiment tracking, model registry, and LightGBM booster export."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from mlflow import MlflowClient

from uplift.features import build_feature_matrix
from uplift.learners import LGBM_PARAMS, check_binary_treatment
from uplift.metrics import K_FRACTIONS, auuc, uplift_at_k
from uplift.split import SPLIT_SEED, TEST_SIZE, split_train_test

EXPERIMENT_NAME: str = "hillstrom-s-learner"
REGISTRY_NAMES: dict[str, str] = {
    "conversion": "uplift-s-learner-conversion",
    "visit": "uplift-s-learner-visit",
}
CHAMPION_ALIAS: str = "champion"


@dataclass(frozen=True)
class RegisteredTargetResult:
    """Summary of one registered S-learner run and exported model directory."""

    target: str
    registered_model_name: str
    version: str
    alias: str
    run_id: str
    metrics: dict[str, float]
    export_dir: Path


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_git_commit() -> str:
    """Return HEAD git commit hash, or ``'unknown'`` if git is unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def is_git_dirty() -> bool:
    """Return True when ``git status --porcelain`` has any uncommitted changes."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(out.strip())
    except Exception:
        return True


def fit_s_learner_classifier(
    x_tr: pd.DataFrame,
    t_tr: np.ndarray,
    y_tr: np.ndarray,
) -> tuple[LGBMClassifier, list[str]]:
    """Fit an S-learner LGBMClassifier with fixed Phase 3 hyperparameters."""
    t_arr = check_binary_treatment(t_tr)
    x_with_t = x_tr.assign(treatment=t_arr)
    model = LGBMClassifier(**LGBM_PARAMS, verbose=-1)
    model.fit(x_with_t, np.asarray(y_tr))
    return model, list(x_with_t.columns)


def score_s_learner_classifier(model: LGBMClassifier, x_te: pd.DataFrame) -> np.ndarray:
    """Score CATE = P(Y=1 | X, T=1) - P(Y=1 | X, T=0) from a fitted S-learner classifier."""
    p1 = model.predict_proba(x_te.assign(treatment=1))[:, 1]
    p0 = model.predict_proba(x_te.assign(treatment=0))[:, 1]
    return np.asarray(p1 - p0, dtype=float)


def compute_phase2_point_metrics(
    y_te: np.ndarray,
    t_te: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    """Compute Phase 2 point metrics (AUUC, uplift@10/20/30, test ATE)."""
    y_arr = np.asarray(y_te, dtype=float)
    t_arr = np.asarray(t_te, dtype=int)
    metrics: dict[str, float] = {
        "auuc": float(auuc(y_arr, t_arr, scores)),
        "test_ate": float(y_arr[t_arr == 1].mean() - y_arr[t_arr == 0].mean()),
    }
    for k in K_FRACTIONS:
        metrics[f"uplift_at_{round(k * 100)}"] = float(uplift_at_k(y_arr, t_arr, scores, k))
    return metrics


def _ensure_experiment(client: MlflowClient, name: str, artifact_dir: Path) -> str:
    existing = client.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return client.create_experiment(name, artifact_location=artifact_dir.resolve().as_uri())


def train_log_register_export(
    df: pd.DataFrame,
    raw_data_path: Path | str,
    tracking_db: Path | str = Path("mlflow.db"),
    artifact_dir: Path | str = Path("mlartifacts"),
    models_dir: Path | str = Path("models"),
    targets: tuple[str, ...] = ("conversion", "visit"),
) -> list[RegisteredTargetResult]:
    """Train S-learners on Phase 2 split, log/register in MLflow, and export champions."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    db_path = Path(tracking_db).resolve()
    art_path = Path(artifact_dir).resolve()
    models_base = Path(models_dir)

    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    exp_id = _ensure_experiment(client, EXPERIMENT_NAME, art_path)

    train, test = split_train_test(df, seed=SPLIT_SEED, test_size=TEST_SIZE)
    x_tr = build_feature_matrix(train)
    x_te = build_feature_matrix(test, columns=list(x_tr.columns))
    t_tr = train["treatment"].to_numpy()
    t_te = test["treatment"].to_numpy()

    git_commit = current_git_commit()
    git_dirty = is_git_dirty()
    data_hash = sha256_file(raw_data_path)
    training_date = datetime.now(UTC).isoformat()

    common_tags = {
        "git_commit": git_commit,
        "git_dirty": str(git_dirty).lower(),
        "data_sha256": data_hash,
        "python_version": platform.python_version(),
        "lightgbm_version": lgb.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "mlflow_version": mlflow.__version__,
        "mlops_note": (
            "MLOps demonstration; offline conversion AUUC is not distinguishable from random."
        ),
    }

    results: list[RegisteredTargetResult] = []
    for target in targets:
        y_tr = train[target].to_numpy()
        y_te = test[target].to_numpy()

        model, feature_columns = fit_s_learner_classifier(x_tr, t_tr, y_tr)
        scores = score_s_learner_classifier(model, x_te)
        metrics = compute_phase2_point_metrics(y_te, t_te, scores)

        registered_name = REGISTRY_NAMES[target]
        with mlflow.start_run(experiment_id=exp_id, run_name=f"s-learner-{target}") as run:
            mlflow.log_params(
                {
                    **{f"lgbm_{k}": v for k, v in LGBM_PARAMS.items()},
                    "target": target,
                    "learner": "S-learner",
                    "split_seed": SPLIT_SEED,
                    "test_size": TEST_SIZE,
                    "n_train": int(len(train)),
                    "n_test": int(len(test)),
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.set_tags({**common_tags, "target": target})
            model_info = mlflow.lightgbm.log_model(model, name="model")
            mv = mlflow.register_model(model_uri=model_info.model_uri, name=registered_name)
            client.set_registered_model_alias(
                name=registered_name,
                alias=CHAMPION_ALIAS,
                version=mv.version,
            )

        # Load back via the champion alias and export LightGBM booster text + metadata
        champion_model = mlflow.lightgbm.load_model(f"models:/{registered_name}@{CHAMPION_ALIAS}")
        export_dir = models_base / target
        export_dir.mkdir(parents=True, exist_ok=True)
        champion_model.booster_.save_model(str(export_dir / "model.txt"))
        (export_dir / "feature_columns.json").write_text(
            json.dumps(feature_columns, indent=2), encoding="utf-8"
        )
        metadata = {
            "target": target,
            "registered_model_name": registered_name,
            "version": str(mv.version),
            "alias": CHAMPION_ALIAS,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "data_hash": data_hash,
            "training_date": training_date,
            "mlflow_run_id": run.info.run_id,
            "metrics": metrics,
        }
        (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        results.append(
            RegisteredTargetResult(
                target=target,
                registered_model_name=registered_name,
                version=str(mv.version),
                alias=CHAMPION_ALIAS,
                run_id=run.info.run_id,
                metrics=metrics,
                export_dir=export_dir,
            )
        )

    return results
