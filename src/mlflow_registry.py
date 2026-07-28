"""
Módulo de registro en MLflow.

Toma el estado final que devuelve decision_agent.run_agent() y lo registra
en MLflow:
- un run por cada intento del agente (params + métricas en VALIDATION,
  prefijo val_), para poder ver en la UI la evolución de los reintentos
- las métricas finales en TEST (prefijo test_), calculadas una sola vez,
  como número honesto de rendimiento (nunca usado para decidir)
- el modelo final, con mlflow.sklearn.log_model
- si la decisión fue "promote", además lo da de alta en el Model Registry

La URI de tracking y el nombre del experimento salen de config["mlflow"],
igual que el resto de módulos leen su configuración del mismo YAML.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

from decision_agent import AgentState, run_agent
from ingest import load_config, load_dataset
from preprocess import PreprocessedData, preprocess


def _configure_mlflow(config: dict[str, Any]) -> None:
    """Configura tracking URI y experimento a partir de config['mlflow']."""
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", mlflow_cfg.get("tracking_uri", "http://localhost:5000"))
    experiment_name = mlflow_cfg.get("experiment_name", "default")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def register_run(final_state: AgentState, config: dict[str, Any], data: PreprocessedData) -> str:
    """
    Registra en MLflow el resultado completo del agente:
    - un run "padre" con el resumen (decisión final, nº de intentos, métricas finales)
    - dentro de él, la evolución de la métrica de decisión por cada intento
    - el modelo final (preprocesador + estimador combinados en un solo Pipeline,
      para que quien sirva el modelo pueda pasarle datos crudos), y su registro
      en el Model Registry si decision == "promote"

    Devuelve el run_id del run creado.
    """
    _configure_mlflow(config)

    dataset_cfg = config["dataset"]
    decision_cfg = config["decision"]
    mlflow_cfg = config.get("mlflow", {})

    estimator = final_state["estimator"]
    eval_result = final_state["eval_result"]
    test_eval_result = final_state["test_eval_result"]
    decision = final_state["decision"]
    history = final_state["history"]

    with mlflow.start_run() as run:
        # --- Parámetros generales del experimento ---
        mlflow.log_params(
            {
                "dataset_name": dataset_cfg["name"],
                "problem_type": dataset_cfg["problem_type"],
                "model_type": config["model"]["type"],
                "decision_metric": decision_cfg["metric"],
                "decision_threshold": decision_cfg["threshold"],
                "decision_direction": decision_cfg.get("direction", "minimize"),
                "max_retries": final_state["max_retries"],
                "retries_used": final_state["retry_count"],
            }
        )

        # --- Hiperparámetros del mejor estimador encontrado ---
        try:
            mlflow.log_params({f"model__{k}": v for k, v in estimator.get_params().items()})
        except Exception:
            # Si el estimador no expone get_params() de forma estándar, no bloqueamos el run
            pass

        # --- Evolución de la métrica de decisión a lo largo de los reintentos (VALIDATION) ---
        for attempt in history:
            mlflow.log_metric(f"val_{attempt['metric']}_per_attempt", attempt["value"], step=attempt["attempt"])

        # --- Métricas finales del mejor candidato, separadas por split ---
        # val_*: lo que usó el agente para decidir. test_*: número honesto final,
        # calculado una sola vez, nunca usado para decidir. Ver decision_agent.py.
        mlflow.log_metrics({f"val_{k}": v for k, v in eval_result.metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_eval_result.metrics.items()})

        # --- Resultado de la decisión del agente ---
        mlflow.set_tag("agent_decision", decision)
        mlflow.log_param("attempts_total", len(history))

        # --- Explicación en lenguaje natural (LLM o fallback, ver explain.py) ---
        explanation = final_state.get("explanation")
        if explanation:
            mlflow.set_tag("agent_explanation", explanation)
            mlflow.log_text(explanation, "explanation.txt")

        # --- Modelo ---
        registered_model_name = None
        if decision == "promote":
            registered_model_name = mlflow_cfg.get("registered_model_name", f"{dataset_cfg['name']}_model")

        full_pipeline = Pipeline(
            [
                ("preprocessor", data.preprocessor),
                ("model", estimator),
            ]
        )

        mlflow.sklearn.log_model(
            sk_model=full_pipeline,
            name="model",
            registered_model_name=registered_model_name,
        )

        run_id = run.info.run_id

    return run_id


def main() -> None:
    """Ejecuta el pipeline completo: ingesta -> preprocesado -> agente -> registro en MLflow."""
    parser = argparse.ArgumentParser(description="Registro en MLflow del resultado del agente")
    parser.add_argument("--config", type=str, default="configs/california_housing.yaml")
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    config = load_config(args.config)
    df = load_dataset(config)
    data = preprocess(df, config)

    final_state = run_agent(data, config, max_retries=args.max_retries)
    run_id = register_run(final_state, config, data)

    print(f"Decisión del agente: {final_state['decision']}")
    print(f"Run registrado en MLflow: {run_id}")
    if final_state["decision"] == "promote":
        model_name = config.get("mlflow", {}).get("registered_model_name", "modelo")
        print(f"Modelo registrado en el Model Registry como: {model_name}")
    print(f"\nExplicación:\n{final_state['explanation']}")


if __name__ == "__main__":
    main()