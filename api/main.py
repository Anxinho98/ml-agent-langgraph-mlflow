"""
API de predicción con FastAPI.

Carga la ÚLTIMA versión del modelo registrado en MLflow (el que ya incluye
preprocesador + estimador combinados, ver mlflow_registry.py) y expone dos
endpoints:

- GET  /health   -> confirma que la API está viva y qué modelo tiene cargado
- POST /predict  -> recibe features crudas en JSON y devuelve la predicción

Como el resto del proyecto, esta API es agnóstica al dataset: el nombre del
modelo y la lista de features esperadas salen de la config YAML indicada en
la variable de entorno CONFIG_PATH.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ingest import load_config  # noqa: E402

CONFIG_PATH = os.environ.get("CONFIG_PATH", "configs/california_housing.yaml")

# Estado global de la app: modelo cargado + metadata + features esperadas.
# Se rellena en el lifespan de startup, no en cada request.
model_state: dict[str, Any] = {
    "model": None,
    "model_name": None,
    "model_version": None,
    "expected_features": None,
}


def _load_latest_model(config: dict[str, Any]) -> tuple[Any, str, str]:
    """Carga la última versión registrada del modelo en MLflow."""
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "http://localhost:5000")
    model_name = mlflow_cfg.get("registered_model_name")

    if not model_name:
        raise ValueError("La config no define mlflow.registered_model_name")

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise RuntimeError(
            f"No hay ninguna versión registrada para el modelo '{model_name}'. "
            "Ejecuta primero src/mlflow_registry.py para entrenar y promocionar un modelo."
        )

    latest_version = max(versions, key=lambda v: int(v.version))
    model_uri = f"models:/{model_name}/{latest_version.version}"
    model = mlflow.sklearn.load_model(model_uri)

    return model, model_name, str(latest_version.version)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo una sola vez, al arrancar la API (no en cada request)."""
    config = load_config(CONFIG_PATH)
    model, model_name, model_version = _load_latest_model(config)

    preprocessing_cfg = config["preprocessing"]
    expected_features = (
        preprocessing_cfg.get("numeric_features", [])
        + preprocessing_cfg.get("categorical_features", [])
    )

    model_state["model"] = model
    model_state["model_name"] = model_name
    model_state["model_version"] = model_version
    model_state["expected_features"] = expected_features

    yield

    model_state.clear()


app = FastAPI(title="ML Agent API", lifespan=lifespan)


class PredictRequest(BaseModel):
    """
    Payload de predicción: un diccionario feature -> valor.
    Las features esperadas dependen de la config cargada (numeric_features +
    categorical_features), así que aquí no las tipamos una a una.
    """

    features: dict[str, Any] = Field(
        ...,
        description="Diccionario con las features crudas, ej: {'MedInc': 8.3, 'HouseAge': 30, ...}",
    )


class PredictResponse(BaseModel):
    prediction: float
    model_name: str
    model_version: str


@app.get("/health")
def health() -> dict[str, Any]:
    """Confirma que la API está viva y qué modelo tiene cargado en memoria."""
    if model_state["model"] is None:
        raise HTTPException(status_code=503, detail="El modelo aún no se ha cargado")

    return {
        "status": "ok",
        "model_name": model_state["model_name"],
        "model_version": model_state["model_version"],
        "expected_features": model_state["expected_features"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Recibe features crudas y devuelve la predicción del modelo cargado."""
    if model_state["model"] is None:
        raise HTTPException(status_code=503, detail="El modelo aún no se ha cargado")

    expected = set(model_state["expected_features"])
    received = set(request.features.keys())
    missing = expected - received

    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Faltan features en la petición: {sorted(missing)}",
        )

    # Ignoramos features de más que no espera el modelo, en vez de fallar,
    # para que el cliente no tenga que enviar EXACTAMENTE el set esperado.
    input_df = pd.DataFrame([{k: request.features[k] for k in model_state["expected_features"]}])

    try:
        prediction = model_state["model"].predict(input_df)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al predecir: {exc}") from exc

    return PredictResponse(
        prediction=float(prediction),
        model_name=model_state["model_name"],
        model_version=model_state["model_version"],
    )