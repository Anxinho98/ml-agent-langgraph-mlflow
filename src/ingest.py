"""
Módulo de ingesta de datos.

Lee un dataset a partir de una configuración YAML. Soporta dos fuentes:
- "sklearn": datasets integrados en scikit-learn (por ejemplo, California housing)
- "csv": un archivo CSV local, indicado en config["dataset"]["path"]

El objetivo es que este módulo no cambie nunca al añadir un dataset nuevo:
solo se crea un nuevo archivo YAML en configs/ y se apunta el pipeline a él.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Carga un archivo de configuración YAML y lo devuelve como dict."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de config: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    _validate_config(config)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    """Valida que la config tenga las claves mínimas necesarias."""
    required_top_level = ["dataset", "preprocessing", "model", "decision"]
    for key in required_top_level:
        if key not in config:
            raise ValueError(f"Falta la sección '{key}' en el archivo de config")

    dataset_cfg = config["dataset"]
    required_dataset_keys = ["name", "source", "target_column", "problem_type"]
    for key in required_dataset_keys:
        if key not in dataset_cfg:
            raise ValueError(f"Falta la clave 'dataset.{key}' en el archivo de config")

    if dataset_cfg["source"] not in ("sklearn", "csv"):
        raise ValueError(
            f"dataset.source debe ser 'sklearn' o 'csv', recibido: {dataset_cfg['source']}"
        )

    if dataset_cfg["source"] == "csv" and not dataset_cfg.get("path"):
        raise ValueError("dataset.source es 'csv' pero no se indicó dataset.path")

    if dataset_cfg["problem_type"] not in ("regression", "classification"):
        raise ValueError(
            "dataset.problem_type debe ser 'regression' o 'classification', "
            f"recibido: {dataset_cfg['problem_type']}"
        )


def load_dataset(config: dict[str, Any]) -> pd.DataFrame:
    """
    Carga el dataset indicado en la config y devuelve un DataFrame único
    que incluye tanto las features como la columna target.
    """
    dataset_cfg = config["dataset"]
    source = dataset_cfg["source"]

    if source == "sklearn":
        df = _load_from_sklearn(dataset_cfg["name"])
    elif source == "csv":
        df = _load_from_csv(dataset_cfg["path"])
    else:
        # _validate_config ya descarta este caso, pero lo dejamos por seguridad.
        raise ValueError(f"Fuente de dataset no soportada: {source}")

    target_column = dataset_cfg["target_column"]
    if target_column not in df.columns:
        raise ValueError(
            f"La columna target '{target_column}' no está en el dataset. "
            f"Columnas disponibles: {list(df.columns)}"
        )

    return df


def _load_from_sklearn(dataset_name: str) -> pd.DataFrame:
    """
    Carga un dataset integrado en scikit-learn por nombre.
    Añade más 'elif' aquí a medida que necesites otros datasets de sklearn.
    """
    if dataset_name == "california_housing":
        from sklearn.datasets import fetch_california_housing

        raw = fetch_california_housing(as_frame=True)
        df = raw.frame  # ya incluye features + target en un solo DataFrame
        return df

    raise ValueError(
        f"Dataset de sklearn no reconocido: '{dataset_name}'. "
        "Añade un nuevo caso en _load_from_sklearn si necesitas otro."
    )


def _load_from_csv(path: str) -> pd.DataFrame:
    """Carga un dataset desde un archivo CSV local."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo CSV: {csv_path}")
    return pd.read_csv(csv_path)


def main() -> None:
    """Punto de entrada para probar la ingesta de forma aislada desde la terminal."""
    parser = argparse.ArgumentParser(description="Ingesta de datos según config YAML")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/california_housing.yaml",
        help="Ruta al archivo de configuración YAML",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    df = load_dataset(config)

    print(f"Dataset: {config['dataset']['name']}")
    print(f"Filas: {df.shape[0]}, Columnas: {df.shape[1]}")
    print(f"Target: {config['dataset']['target_column']}")
    print("\nPrimeras filas:")
    print(df.head())


if __name__ == "__main__":
    main()