"""
Fixtures compartidas por toda la suite de tests.

Usamos un dataset SINTÉTICO (no California housing real) por dos motivos:
1. Velocidad: los tests corren en segundos, no minutos, y no dependen de
   descargar nada por red (importante también para que el CI no falle por
   temas de red).
2. Determinismo: con semilla fija, el resultado es siempre el mismo.

Los tests no verifican "el mejor modelo posible", verifican que el PIPELINE
se comporta como se espera (splits correctos, decisiones correctas, API
responde bien) — el dataset sintético es perfecto para eso.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Permite "from ingest import ..." etc. igual que hacen los propios módulos
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def synthetic_csv(tmp_path: Path) -> Path:
    """Genera un CSV sintético de regresión con las mismas columnas que California housing."""
    rng = np.random.default_rng(42)
    n = 400
    df = pd.DataFrame(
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
    df["MedHouseVal"] = 0.4 * df["MedInc"] + 0.01 * df["HouseAge"] + rng.normal(0, 0.5, n)

    csv_path = tmp_path / "synthetic.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def build_test_config(csv_path: Path, tracking_uri: str) -> dict:
    """
    Construye una config de test. Es una función normal (no una fixture) para
    poder reutilizarla tanto desde fixtures function-scoped como module-scoped
    sin chocar con las reglas de scope de pytest.
    """
    return {
        "dataset": {
            "name": "synthetic",
            "source": "csv",
            "path": str(csv_path),
            "target_column": "MedHouseVal",
            "problem_type": "regression",
        },
        "preprocessing": {
            "numeric_features": [
                "MedInc",
                "HouseAge",
                "AveRooms",
                "AveBedrms",
                "Population",
                "AveOccup",
                "Latitude",
                "Longitude",
            ],
            "categorical_features": [],
            "test_size": 0.2,
            "val_size": 0.2,
            "random_state": 42,
        },
        "model": {
            "type": "random_forest",
            "param_grid": {"n_estimators": [20], "max_depth": [5]},
        },
        "decision": {
            "metric": "rmse",
            "threshold": 0.6,
            "direction": "minimize",
        },
        "mlflow": {
            "tracking_uri": tracking_uri,
            "experiment_name": "test_experiment",
            "registered_model_name": "test_model",
        },
        "llm": {"enabled": False},
    }


@pytest.fixture
def base_config(synthetic_csv: Path, tmp_path: Path) -> dict:
    """
    Config base para tests: apunta al CSV sintético, grid pequeño (tests rápidos),
    LLM desactivado (los tests no dependen de tener Ollama corriendo), y MLflow
    apuntando a un sqlite temporal aislado por test.
    """
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"
    return build_test_config(synthetic_csv, tracking_uri)