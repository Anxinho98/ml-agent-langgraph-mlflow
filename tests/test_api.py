"""
Tests de api/main.py.

A diferencia de los otros tests, aquí sí necesitamos un modelo REAL registrado
en MLflow (la API lo carga al arrancar).

Nota importante: registramos el modelo UNA SOLA VEZ para todo el módulo
(fixture module-scoped), usando la MISMA tracking_uri para todos los tests
de este archivo. Si se usara una tracking_uri nueva por cada test (como en
los demás módulos), el cliente interno de MLflow arrastra caché entre
cambios de URI dentro del mismo proceso y deja de encontrar lo recién
registrado — algo que nunca ocurre en producción real, donde
mlflow_registry.py y la API corren como procesos separados, cada uno con
su propia URI fija durante toda su vida.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import yaml
from decision_agent import run_agent
from fastapi.testclient import TestClient
from ingest import load_dataset
from mlflow_registry import register_run
from preprocess import preprocess

API_DIR = Path(__file__).resolve().parent.parent / "api"


@pytest.fixture(scope="module")
def registered_model_config(tmp_path_factory):
    """Entrena y registra UN modelo, una sola vez, compartido por todos los tests de este módulo."""
    tmp_path = tmp_path_factory.mktemp("api_tests")

    csv_path = tmp_path / "synthetic.csv"
    import numpy as np
    import pandas as pd

    from conftest import build_test_config

    rng = np.random.default_rng(42)
    n = 400
    df_source = pd.DataFrame(
        {
            "MedInc": rng.uniform(1, 10, n),
            "HouseAge": rng.uniform(1, 50, n),
            "AveRooms": rng.uniform(3, 8, n),
            "AveBedrms": rng.uniform(0.8, 1.5, n),
            "Population": rng.uniform(200, 3000, n),
            "AveOccup": rng.uniform(1.5, 4, n),
            "Latitude": rng.uniform(32, 42, n),
            "Longitude": rng.uniform(-124, -114, n),
        }
    )
    df_source["MedHouseVal"] = 0.4 * df_source["MedInc"] + 0.01 * df_source["HouseAge"] + rng.normal(0, 0.5, n)
    df_source.to_csv(csv_path, index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"
    config = build_test_config(csv_path, tracking_uri)
    config["decision"]["threshold"] = 2.0  # fuerza "promote" para garantizar que hay modelo

    df = load_dataset(config)
    data = preprocess(df, config)
    final_state = run_agent(data, config, max_retries=1)
    assert final_state["decision"] == "promote", "La fixture asume promote, revisa el umbral de prueba"
    register_run(final_state, config, data)

    config_path = tmp_path / "api_test_config.yaml"
    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)

    return {"config": config, "config_path": config_path}


@pytest.fixture
def api_client(registered_model_config, monkeypatch):
    """Levanta la API apuntando al modelo ya registrado por registered_model_config."""
    config = registered_model_config["config"]

    monkeypatch.setenv("CONFIG_PATH", str(registered_model_config["config_path"]))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])

    sys.path.insert(0, str(API_DIR))
    if "main" in sys.modules:
        importlib.reload(sys.modules["main"])
    import main as api_main

    importlib.reload(api_main)  # relee CONFIG_PATH del entorno que acabamos de fijar

    with TestClient(api_main.app) as client:
        yield client


def test_health_returns_loaded_model_info(api_client):
    response = api_client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "test_model"
    assert "MedInc" in body["expected_features"]


def test_predict_with_complete_features_returns_prediction(api_client):
    payload = {
        "features": {
            "MedInc": 8.3,
            "HouseAge": 30,
            "AveRooms": 6.1,
            "AveBedrms": 1.0,
            "Population": 800,
            "AveOccup": 2.5,
            "Latitude": 34.1,
            "Longitude": -118.3,
        }
    }

    response = api_client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["prediction"], float)
    assert body["model_name"] == "test_model"


def test_predict_with_missing_features_returns_422(api_client):
    response = api_client.post("/predict", json={"features": {"MedInc": 8.3}})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "HouseAge" in detail  # debe listar explícitamente qué falta


def test_predict_ignores_extra_unexpected_features(api_client):
    """Enviar features de más (no esperadas) no debe romper la predicción."""
    payload = {
        "features": {
            "MedInc": 8.3,
            "HouseAge": 30,
            "AveRooms": 6.1,
            "AveBedrms": 1.0,
            "Population": 800,
            "AveOccup": 2.5,
            "Latitude": 34.1,
            "Longitude": -118.3,
            "columna_no_esperada": 999,
        }
    }

    response = api_client.post("/predict", json=payload)

    assert response.status_code == 200