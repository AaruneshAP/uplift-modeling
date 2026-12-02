"""FastAPI scoring service for exported S-learner LightGBM boosters."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import lightgbm as lgb
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from uplift.features import build_s_learner_serving_pair

TargetName = Literal["conversion", "visit"]


class ScoreRequest(BaseModel):
    """Validated scoring request matching Hillstrom customer covariates."""

    model_config = ConfigDict(extra="forbid")

    target: TargetName
    recency: int = Field(..., ge=1, le=12)
    history: float = Field(..., ge=0.0, allow_inf_nan=False)
    mens: Literal[0, 1]
    womens: Literal[0, 1]
    newbie: Literal[0, 1]
    zip_code: Literal["Rural", "Surburban", "Urban"]
    channel: Literal["Phone", "Web", "Multichannel"]


class ScoreResponse(BaseModel):
    """Estimated treated/control probabilities and CATE uplift."""

    target: TargetName
    model_version: str
    p_treated: float
    p_control: float
    cate: float


@dataclass
class LoadedModel:
    """In-memory bundle for one exported champion S-learner booster."""

    target: str
    booster: lgb.Booster
    feature_columns: list[str]
    metadata: dict[str, object]


def load_models_from_dir(model_dir: Path | str) -> dict[str, LoadedModel]:
    """Load exported champion boosters and metadata from ``model_dir``."""
    base = Path(model_dir)
    loaded: dict[str, LoadedModel] = {}
    for target in ("conversion", "visit"):
        target_dir = base / target
        model_path = target_dir / "model.txt"
        cols_path = target_dir / "feature_columns.json"
        meta_path = target_dir / "metadata.json"
        if not (model_path.exists() and cols_path.exists() and meta_path.exists()):
            continue
        booster = lgb.Booster(model_file=str(model_path))
        feature_columns = json.loads(cols_path.read_text(encoding="utf-8"))
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        loaded[target] = LoadedModel(
            target=target,
            booster=booster,
            feature_columns=list(feature_columns),
            metadata=dict(metadata),
        )
    return loaded


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load champion models once at startup from MODEL_DIR (default ./models)."""
    model_dir = Path(os.environ.get("MODEL_DIR", "./models"))
    application.state.model_dir = str(model_dir)
    application.state.models = load_models_from_dir(model_dir)
    yield


app = FastAPI(
    title="Hillstrom Causal Uplift Scoring API",
    version="0.1.0",
    description=(
        "MLOps demonstration API serving S-learner LightGBM boosters. "
        "Note: conversion AUUC was not distinguishable from random in offline evaluation."
    ),
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return 422 validation errors without ``input`` or ``ctx`` so NaN/Inf remain JSON-safe."""
    details = [
        {
            "loc": list(err.get("loc", ())),
            "msg": err.get("msg", ""),
            "type": err.get("type", ""),
        }
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": details})


def _get_models() -> dict[str, LoadedModel]:
    models: dict[str, LoadedModel] | None = getattr(app.state, "models", None)
    if models is None:
        model_dir = Path(os.environ.get("MODEL_DIR", "./models"))
        app.state.model_dir = str(model_dir)
        models = load_models_from_dir(model_dir)
        app.state.models = models
    return models


@app.get("/health")
def health() -> dict[str, object]:
    """Health check reporting loaded target models."""
    models = _get_models()
    if not models:
        raise HTTPException(status_code=503, detail="No exported models loaded")
    return {
        "status": "ok",
        "loaded_targets": sorted(models.keys()),
    }


@app.get("/model-info")
def model_info() -> dict[str, object]:
    """Return metadata for each loaded champion model."""
    models = _get_models()
    return {
        "note": (
            "MLOps demonstration service. Earlier offline evaluations showed conversion "
            "ranking AUUC is not distinguishable from random targeting."
        ),
        "models": {
            target: {
                **bundle.metadata,
                "feature_columns": bundle.feature_columns,
            }
            for target, bundle in sorted(models.items())
        },
    }


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    """Compute S-learner CATE = P(Y=1 | X, T=1) - P(Y=1 | X, T=0) for one customer."""
    models = _get_models()
    bundle = models.get(request.target)
    if bundle is None:
        raise HTTPException(
            status_code=404, detail=f"Model for target '{request.target}' not found"
        )

    payload = request.model_dump(exclude={"target"})
    pair = build_s_learner_serving_pair(payload, bundle.feature_columns)
    preds = bundle.booster.predict(pair)
    p_treated = float(preds[0])
    p_control = float(preds[1])
    return ScoreResponse(
        target=request.target,
        model_version=str(bundle.metadata.get("version", "unknown")),
        p_treated=p_treated,
        p_control=p_control,
        cate=p_treated - p_control,
    )
