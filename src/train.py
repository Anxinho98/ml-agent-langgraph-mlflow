"""
Módulo de entrenamiento.

Entrena uno o varios modelos candidatos según lo declarado en config["model"],
usando GridSearchCV sobre los datos ya preprocesados.

Al igual que ingest.py y preprocess.py, este módulo está pensado para no
cambiar al añadir un dataset nuevo: lo que sí puede crecer es la lista de
algoritmos soportados en build_estimator, a medida que quieras experimentar
con otros modelos además de Random Forest.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV

from ingest import load_config, load_dataset
from preprocess import PreprocessedData, preprocess


@dataclass
class TrainingResult:
    """Contenedor con el resultado del entrenamiento."""

    best_estimator: BaseEstimator
    best_params: dict[str, Any]
    best_cv_score: float
    cv_results: dict[str, Any]


def build_estimator(config: dict[str, Any]) -> BaseEstimator:
    """
    Devuelve una instancia sin ajustar del modelo declarado en config["model"]["type"].
    Añade más 'elif' aquí para soportar otros algoritmos (ej. GradientBoosting, SVM...).
    """
    model_cfg = config["model"]
    model_type = model_cfg["type"]
    problem_type = config["dataset"]["problem_type"]
    random_state = config["preprocessing"].get("random_state", 42)

    if model_type == "random_forest":
        if problem_type == "regression":
            return RandomForestRegressor(random_state=random_state)
        elif problem_type == "classification":
            return RandomForestClassifier(random_state=random_state)
        else:
            raise ValueError(f"problem_type no soportado: {problem_type}")

    raise ValueError(
        f"model.type no reconocido: '{model_type}'. "
        "Añade un nuevo caso en build_estimator si necesitas otro algoritmo."
    )


def _scoring_for(config: dict[str, Any]) -> str:
    """
    Traduce config["decision"]["metric"] al string de scoring que espera
    GridSearchCV. GridSearchCV siempre maximiza el score, así que las
    métricas donde "menor es mejor" (rmse, mae) se pasan como negativas.
    """
    metric = config["decision"]["metric"]

    mapping = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
        "accuracy": "accuracy",
        "f1": "f1_weighted",
    }

    if metric not in mapping:
        raise ValueError(
            f"decision.metric no reconocida: '{metric}'. "
            f"Métricas soportadas: {list(mapping.keys())}"
        )

    return mapping[metric]


def train(data: PreprocessedData, config: dict[str, Any]) -> TrainingResult:
    """
    Entrena el modelo con GridSearchCV sobre el param_grid de la config,
    usando la métrica declarada en decision.metric para elegir el mejor candidato.
    """
    estimator = build_estimator(config)
    param_grid = config["model"].get("param_grid", {})
    scoring = _scoring_for(config)

    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring=scoring,
        cv=5,
        n_jobs=-1,
        refit=True,
    )
    search.fit(data.X_train, data.y_train)

    return TrainingResult(
        best_estimator=search.best_estimator_,
        best_params=search.best_params_,
        best_cv_score=search.best_score_,
        cv_results=search.cv_results_,
    )


def main() -> None:
    """Punto de entrada para probar el entrenamiento de forma aislada."""
    parser = argparse.ArgumentParser(description="Entrenamiento de modelo según config YAML")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/california_housing.yaml",
        help="Ruta al archivo de configuración YAML",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    df = load_dataset(config)
    data = preprocess(df, config)
    result = train(data, config)

    print(f"Modelo: {config['model']['type']}")
    print(f"Mejores hiperparámetros: {result.best_params}")
    print(f"Mejor score CV ({config['decision']['metric']}): {result.best_cv_score:.4f}")


if __name__ == "__main__":
    main()