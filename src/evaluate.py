"""
Módulo de evaluación.

Calcula métricas sobre uno de los TRES splits (train/val/test) del modelo ya
entrenado. A diferencia del score de GridSearchCV (que puede venir en
negativo, ver train.py), aquí las métricas siempre se devuelven en su valor
"natural" (RMSE positivo, accuracy entre 0 y 1, etc.).

Importante: quién llama a evaluate() decide con qué split evaluar mediante
el parámetro `split`. decision_agent.py usa split="val" para decidir
(promote/retrain), y usa split="test" una sola vez, al final, solo para
reportar el número final — nunca para decidir. Ver preprocess.py para la
justificación completa de por qué train/val/test y no solo train/test.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from ingest import load_config, load_dataset
from preprocess import PreprocessedData, preprocess
from train import train

Split = Literal["train", "val", "test"]


@dataclass
class EvaluationResult:
    """Contenedor con todas las métricas calculadas sobre el split indicado."""

    metrics: dict[str, float]
    decision_metric_value: float  # el valor concreto que usará el agente de decisión
    problem_type: str
    split: Split


def evaluate(
    estimator: BaseEstimator,
    data: PreprocessedData,
    config: dict[str, Any],
    split: Split = "test",
) -> EvaluationResult:
    """
    Calcula las métricas relevantes sobre el split indicado ("train", "val" o
    "test") según el tipo de problema, y extrae además el valor de la métrica
    concreta que usa decision_agent.py.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"split debe ser 'train', 'val' o 'test', recibido: {split}")

    problem_type = config["dataset"]["problem_type"]
    X = getattr(data, f"X_{split}")
    y_true = getattr(data, f"y_{split}")
    y_pred = estimator.predict(X)

    if problem_type == "regression":
        metrics = _regression_metrics(y_true, y_pred)
    elif problem_type == "classification":
        metrics = _classification_metrics(y_true, y_pred)
    else:
        raise ValueError(f"problem_type no soportado: {problem_type}")

    decision_metric_name = config["decision"]["metric"]
    if decision_metric_name not in metrics:
        raise ValueError(
            f"decision.metric ('{decision_metric_name}') no está entre las métricas "
            f"calculadas para problem_type='{problem_type}': {list(metrics.keys())}"
        )

    return EvaluationResult(
        metrics=metrics,
        decision_metric_value=metrics[decision_metric_name],
        problem_type=problem_type,
        split=split,
    )


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    accuracy = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="weighted"))
    return {"accuracy": accuracy, "f1": f1}


def main() -> None:
    """Punto de entrada para probar la evaluación de forma aislada (entrena + evalúa)."""
    parser = argparse.ArgumentParser(description="Evaluación de modelo según config YAML")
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
    training_result = train(data, config)

    val_result = evaluate(training_result.best_estimator, data, config, split="val")
    test_result = evaluate(training_result.best_estimator, data, config, split="test")

    print(f"Modelo: {config['model']['type']} ({val_result.problem_type})")
    print("\nMétricas en VALIDATION (esto es lo que usaría el agente para decidir):")
    for name, value in val_result.metrics.items():
        print(f"  {name}: {value:.4f}")
    print(
        "\nMétricas en TEST (el número final honesto, nunca usado para decidir):"
    )
    for name, value in test_result.metrics.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()