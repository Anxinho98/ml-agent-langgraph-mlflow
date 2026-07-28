"""
Módulo de preprocesado.

Toma el DataFrame crudo (de ingest.py) y la config YAML, y produce TRES
splits, no dos:

- train: para entrenar (GridSearchCV hace su propia validación cruzada
  interna sobre este split, eso no es fuga de datos).
- val:   para que el agente de decisión evalúe y decida (promote/retrain).
  Se puede consultar varias veces sin problema, es justo para eso.
- test:  se toca UNA SOLA VEZ, al final, después de que la decisión ya esté
  tomada. Es el número "de verdad" que se reporta. Si se usara para decidir
  (como en la versión anterior de este módulo), estarías filtrando
  información del test hacia la decisión cada vez que reintentas, y las
  métricas finales dejarían de ser una estimación honesta del rendimiento
  en datos nuevos.

Al igual que ingest.py, este módulo no debería cambiar al añadir un dataset
nuevo: las columnas numéricas/categóricas y el target vienen siempre de la config.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ingest import load_config, load_dataset


@dataclass
class PreprocessedData:
    """Contenedor con los tres splits ya transformados."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: list[str]


def build_preprocessor(config: dict[str, Any]) -> ColumnTransformer:
    """
    Construye un ColumnTransformer a partir de las columnas declaradas en la
    config. Numéricas -> StandardScaler. Categóricas -> OneHotEncoder.
    """
    preprocessing_cfg = config["preprocessing"]
    numeric_features = preprocessing_cfg.get("numeric_features", [])
    categorical_features = preprocessing_cfg.get("categorical_features", [])

    if not numeric_features and not categorical_features:
        raise ValueError(
            "La config no declara ninguna columna en 'numeric_features' "
            "ni en 'categorical_features'"
        )

    transformers = []

    if numeric_features:
        transformers.append(
            ("num", StandardScaler(), numeric_features)
        )

    if categorical_features:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def split_data(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Separa el DataFrame en train/val/test según la config.

    test_size y val_size son ambos fracciones DEL TOTAL (no del resto), para
    que sea intuitivo leer la config: test_size=0.2, val_size=0.2 significa
    "20% test, 20% val, 60% train", sin tener que hacer cuentas mentales.
    """
    dataset_cfg = config["dataset"]
    preprocessing_cfg = config["preprocessing"]

    target_column = dataset_cfg["target_column"]
    feature_columns = (
        preprocessing_cfg.get("numeric_features", [])
        + preprocessing_cfg.get("categorical_features", [])
    )

    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Columnas declaradas en config pero ausentes en el dataset: {missing}")

    X = df[feature_columns]
    y = df[target_column]

    test_size = preprocessing_cfg.get("test_size", 0.2)
    val_size = preprocessing_cfg.get("val_size", 0.2)
    random_state = preprocessing_cfg.get("random_state", 42)

    if test_size + val_size >= 1.0:
        raise ValueError(
            f"test_size ({test_size}) + val_size ({val_size}) debe ser menor que 1.0, "
            "para dejar algo de datos para train"
        )

    # Para clasificación, estratificamos si el target no es continuo.
    stratify_full = y if dataset_cfg["problem_type"] == "classification" else None

    # Paso 1: separamos test del resto (train+val)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_full
    )

    # Paso 2: separamos val de train, dentro de lo que queda.
    # val_size es una fracción del TOTAL original, así que hay que reescalarla
    # respecto a lo que queda en X_rest (que ya no tiene el test_size fuera).
    val_fraction_of_rest = val_size / (1.0 - test_size)
    stratify_rest = y_rest if dataset_cfg["problem_type"] == "classification" else None

    X_train, X_val, y_train, y_val = train_test_split(
        X_rest,
        y_rest,
        test_size=val_fraction_of_rest,
        random_state=random_state,
        stratify=stratify_rest,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess(df: pd.DataFrame, config: dict[str, Any]) -> PreprocessedData:
    """
    Ejecuta el flujo completo: split en 3 + fit/transform del preprocesador.
    El preprocessor se ajusta SOLO con train, y luego transforma los tres splits
    (nunca se ajusta con val ni con test, para no filtrar información).
    """
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_data(df, config)

    preprocessor = build_preprocessor(config)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names = list(preprocessor.get_feature_names_out())

    return PreprocessedData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train.to_numpy(),
        y_val=y_val.to_numpy(),
        y_test=y_test.to_numpy(),
        preprocessor=preprocessor,
        feature_names=feature_names,
    )


def main() -> None:
    """Punto de entrada para probar el preprocesado de forma aislada."""
    parser = argparse.ArgumentParser(description="Preprocesado de datos según config YAML")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/california_housing.yaml",
        help="Ruta al archivo de configuración YAML",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    df = load_dataset(config)
    result = preprocess(df, config)

    print(f"Dataset: {config['dataset']['name']}")
    print(f"X_train shape: {result.X_train.shape}")
    print(f"X_val shape:   {result.X_val.shape}")
    print(f"X_test shape:  {result.X_test.shape}")
    print(f"y_train shape: {result.y_train.shape}")
    print(f"y_val shape:   {result.y_val.shape}")
    print(f"y_test shape:  {result.y_test.shape}")
    print(f"\nFeatures tras el preprocesado ({len(result.feature_names)}):")
    print(result.feature_names)


if __name__ == "__main__":
    main()