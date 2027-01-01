from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cloudpickle as pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "backend" / "artifacts" / "car_price_model.pkl"


@dataclass
class ModelArtifacts:
    model: Any
    metrics: dict[str, dict[str, float]]
    evaluation: pd.DataFrame
    input_columns: tuple[str, ...]
    categories: dict[str, list[str]]
    make_models: dict[str, list[str]]
    analytics: dict[str, Any]
    train_rows: int
    test_rows: int


@lru_cache(maxsize=1)
def get_model_artifacts() -> ModelArtifacts:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run backend/notebook/carmodel.ipynb first."
        )
    with MODEL_PATH.open("rb") as source:
        return ModelArtifacts(**pickle.load(source))


def predict_price(features: dict[str, Any]) -> float:
    artifacts = get_model_artifacts()
    missing = [column for column in artifacts.input_columns if column not in features]
    if missing:
        raise ValueError(f"Missing required car features: {', '.join(missing)}")
    row = pd.DataFrame([{column: features[column] for column in artifacts.input_columns}])
    try:
        return float(artifacts.model.predict(row)[0])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid car feature values: {exc}") from exc


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    get_model_artifacts()
    yield


app = FastAPI(
    title="Used car price API",
    description="Predicts used-car prices and serves held-out model evaluation data.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any] = Field(description="Car attributes using the dataset column names.")


@app.get("/")
def root() -> dict[str, str]:
    return {"name": "Used car price API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/options")
def options() -> dict[str, Any]:
    artifacts = get_model_artifacts()
    return {"categories": artifacts.categories, "make_models": artifacts.make_models}


@app.get("/analytics")
def analytics() -> dict[str, Any]:
    return get_model_artifacts().analytics


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    artifacts = get_model_artifacts()
    return {
        "target": "Price", "currency": "INR", "train_rows": artifacts.train_rows,
        "test_rows": artifacts.test_rows, "split": "80% train / 20% test; random_state=42",
        "models": artifacts.metrics,
    }


@app.get("/evaluation")
def evaluation() -> dict[str, Any]:
    artifacts = get_model_artifacts()
    return {"rows": artifacts.evaluation.to_dict(orient="records"), "count": artifacts.test_rows}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    try:
        price = predict_price(request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"predicted_price": price, "currency": "INR"}



