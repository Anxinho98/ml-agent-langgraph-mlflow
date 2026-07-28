"""
Agente de decisión, orquestado con LangGraph.

Este es el nodo "inteligente" del pipeline: en vez de terminar tras evaluar,
el grafo decide él solo si el modelo es lo bastante bueno para promocionarse
(según decision.threshold/direction de la config) o si conviene reentrenar
con una variación (aquí, cambiando la semilla) y volver a intentarlo, hasta
un número máximo de reintentos.

Importante (fuga de datos): decide_node compara SIEMPRE contra el split de
VALIDACIÓN (evaluate_node usa split="val"), nunca contra test. El test se
evalúa una única vez, en final_eval_node, DESPUÉS de que la decisión ya esté
tomada — así el número final reportado es una estimación honesta, no un
valor "elegido" tras espiar el test en varios intentos. Ver preprocess.py
para más contexto sobre por qué existen tres splits.

El registro real en MLflow NO ocurre aquí (eso es mlflow_registry.py):
este módulo solo decide "promote" / "retrain" / "reject_max_retries" y deja
el mejor estimador + sus evaluaciones (val y test) listas en el estado final.
"""

from __future__ import annotations

import argparse
import copy
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from evaluate import EvaluationResult, evaluate
from explain import build_explanation
from ingest import load_config, load_dataset
from preprocess import PreprocessedData, preprocess
from train import train


class AgentState(TypedDict):
    config: dict[str, Any]
    data: PreprocessedData
    estimator: Any
    eval_result: EvaluationResult | None       # evaluación en VALIDATION, usada para decidir
    test_eval_result: EvaluationResult | None  # evaluación en TEST, calculada una sola vez al final
    decision: str | None
    retry_count: int
    max_retries: int
    history: list[dict[str, Any]]
    explanation: str | None


def _meets_threshold(value: float, threshold: float, direction: str) -> bool:
    """Compara el valor de la métrica contra el umbral, según la dirección deseada."""
    if direction == "minimize":
        return value <= threshold
    if direction == "maximize":
        return value >= threshold
    raise ValueError(f"decision.direction no soportado: {direction} (usa 'minimize' o 'maximize')")


def train_node(state: AgentState) -> AgentState:
    """
    Entrena un candidato. En cada reintento variamos la semilla aleatoria,
    para que "reentrenar" produzca de verdad un modelo distinto y no un
    bucle infinito con el mismo resultado.
    """
    config = state["config"]
    data = state["data"]

    attempt_config = copy.deepcopy(config)
    base_seed = config["preprocessing"].get("random_state", 42)
    attempt_config["preprocessing"]["random_state"] = base_seed + state["retry_count"]

    result = train(data, attempt_config)
    state["estimator"] = result.best_estimator
    return state


def evaluate_node(state: AgentState) -> AgentState:
    """
    Evalúa el candidato actual sobre VALIDATION (nunca sobre test).
    Esto se ejecuta una vez por cada intento, así que si usara test aquí,
    estaríamos espiando el test en cada reintento — justo la fuga que se evita.
    """
    config = state["config"]
    data = state["data"]
    estimator = state["estimator"]

    eval_result = evaluate(estimator, data, config, split="val")
    state["eval_result"] = eval_result
    return state


def decide_node(state: AgentState) -> AgentState:
    """
    El nodo de decisión propiamente dicho: compara la métrica contra el
    umbral y decide si promover, reentrenar, o rendirse tras agotar reintentos.
    """
    config = state["config"]
    decision_cfg = config["decision"]
    eval_result = state["eval_result"]

    value = eval_result.decision_metric_value
    threshold = decision_cfg["threshold"]
    direction = decision_cfg.get("direction", "minimize")
    passed = _meets_threshold(value, threshold, direction)

    state["history"].append(
        {
            "attempt": state["retry_count"] + 1,
            "metric": decision_cfg["metric"],
            "value": value,
            "threshold": threshold,
            "passed": passed,
        }
    )

    if passed:
        state["decision"] = "promote"
    elif state["retry_count"] + 1 >= state["max_retries"]:
        state["decision"] = "reject_max_retries"
    else:
        state["decision"] = "retrain"
        state["retry_count"] += 1

    return state


def final_eval_node(state: AgentState) -> AgentState:
    """
    Calcula las métricas sobre TEST, una única vez, ahora que la decisión ya
    está tomada (promote o reject_max_retries). Este es el número que se
    reporta como rendimiento final honesto del modelo.
    """
    config = state["config"]
    data = state["data"]
    estimator = state["estimator"]

    state["test_eval_result"] = evaluate(estimator, data, config, split="test")
    return state


def explain_node(state: AgentState) -> AgentState:
    """
    Genera el resumen en lenguaje natural de la decisión ya tomada.
    Solo se alcanza cuando el grafo va a terminar (promote o reject_max_retries),
    nunca en cada reintento intermedio.
    """
    config = state["config"]
    state["explanation"] = build_explanation(state, config)
    return state


def route_after_decision(state: AgentState) -> str:
    """Función de enrutamiento condicional: vuelve a entrenar o pasa a la evaluación final."""
    return "train" if state["decision"] == "retrain" else "final_eval"


def build_graph():
    """Construye y compila el grafo: train -> evaluate(val) -> decide -> (train | final_eval(test) -> explain -> end)."""
    graph = StateGraph(AgentState)
    graph.add_node("train", train_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("decide", decide_node)
    graph.add_node("final_eval", final_eval_node)
    graph.add_node("explain", explain_node)

    graph.set_entry_point("train")
    graph.add_edge("train", "evaluate")
    graph.add_edge("evaluate", "decide")
    graph.add_conditional_edges(
        "decide", route_after_decision, {"train": "train", "final_eval": "final_eval"}
    )
    graph.add_edge("final_eval", "explain")
    graph.add_edge("explain", END)

    return graph.compile()


def run_agent(data: PreprocessedData, config: dict[str, Any], max_retries: int = 3) -> AgentState:
    """Ejecuta el agente completo y devuelve el estado final."""
    app = build_graph()
    initial_state: AgentState = {
        "config": config,
        "data": data,
        "estimator": None,
        "eval_result": None,
        "test_eval_result": None,
        "decision": None,
        "retry_count": 0,
        "max_retries": max_retries,
        "history": [],
        "explanation": None,
    }
    return app.invoke(initial_state)


def main() -> None:
    """Punto de entrada para probar el agente de forma aislada."""
    parser = argparse.ArgumentParser(description="Agente de decisión (LangGraph)")
    parser.add_argument("--config", type=str, default="configs/california_housing.yaml")
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    config = load_config(args.config)
    df = load_dataset(config)
    data = preprocess(df, config)

    final_state = run_agent(data, config, max_retries=args.max_retries)

    print(f"Decisión final: {final_state['decision']}")
    print("\nHistorial de intentos (métrica en VALIDATION):")
    for attempt in final_state["history"]:
        status = "✅ PASA" if attempt["passed"] else "❌ no pasa"
        print(
            f"  Intento {attempt['attempt']}: {attempt['metric']}={attempt['value']:.4f} "
            f"(threshold={attempt['threshold']}) -> {status}"
        )
    print("\nMétricas finales en TEST (nunca usadas para decidir):")
    for name, value in final_state["test_eval_result"].metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"\nExplicación:\n{final_state['explanation']}")


if __name__ == "__main__":
    main()