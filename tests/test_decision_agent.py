"""
Tests de src/decision_agent.py: las dos ramas del grafo (promote / reject),
y que la separación val/test se respete de verdad.
"""

from __future__ import annotations

import copy

from decision_agent import run_agent
from ingest import load_dataset
from preprocess import preprocess


def test_agent_promotes_with_easy_threshold(base_config):
    """Con un umbral fácil de cumplir, el agente debe promover en el primer intento."""
    config = copy.deepcopy(base_config)
    config["decision"]["threshold"] = 2.0  # RMSE=2.0 es un umbral trivial para este dataset

    df = load_dataset(config)
    data = preprocess(df, config)
    final_state = run_agent(data, config, max_retries=3)

    assert final_state["decision"] == "promote"
    assert len(final_state["history"]) == 1
    assert final_state["retry_count"] == 0


def test_agent_rejects_after_max_retries_with_impossible_threshold(base_config):
    """Con un umbral imposible, el agente debe agotar los reintentos y rechazar, no colgarse."""
    config = copy.deepcopy(base_config)
    config["decision"]["threshold"] = 0.0001  # inalcanzable

    df = load_dataset(config)
    data = preprocess(df, config)
    final_state = run_agent(data, config, max_retries=3)

    assert final_state["decision"] == "reject_max_retries"
    assert len(final_state["history"]) == 3  # exactamente max_retries intentos, ni más ni menos


def test_retries_produce_different_models(base_config):
    """
    Los reintentos deben variar la semilla y producir resultados distintos
    (si no, 'reentrenar' sería un bucle infinito con el mismo modelo siempre).
    """
    config = copy.deepcopy(base_config)
    config["decision"]["threshold"] = 0.0001

    df = load_dataset(config)
    data = preprocess(df, config)
    final_state = run_agent(data, config, max_retries=3)

    values = [attempt["value"] for attempt in final_state["history"]]
    assert len(set(values)) > 1, "Los 3 intentos dieron exactamente el mismo RMSE, la semilla no varió"


def test_decision_uses_validation_not_test(base_config):
    """
    La métrica que decide (eval_result) y la métrica final de test
    (test_eval_result) deben ser distintas, porque vienen de splits distintos.
    Si coincidieran exactamente, sería señal de que se están usando los
    mismos datos para decidir y para reportar (la fuga que arreglamos).
    """
    df = load_dataset(base_config)
    data = preprocess(df, base_config)
    final_state = run_agent(data, base_config, max_retries=1)

    val_rmse = final_state["eval_result"].metrics["rmse"]
    test_rmse = final_state["test_eval_result"].metrics["rmse"]

    assert val_rmse != test_rmse
    assert final_state["eval_result"].split == "val"
    assert final_state["test_eval_result"].split == "test"


def test_test_split_evaluated_exactly_once(base_config, monkeypatch):
    """
    El split de test solo debe evaluarse UNA VEZ por ejecución del agente,
    sin importar cuántos reintentos haga internamente (eso es justo lo que
    evita la fuga: no se "espía" el test en cada intento).
    """
    import evaluate as evaluate_module

    config = copy.deepcopy(base_config)
    config["decision"]["threshold"] = 0.0001  # fuerza 3 reintentos completos

    df = load_dataset(config)
    data = preprocess(df, config)

    call_splits = []
    original_evaluate = evaluate_module.evaluate

    def spy_evaluate(estimator, data_arg, cfg, split="test"):
        call_splits.append(split)
        return original_evaluate(estimator, data_arg, cfg, split=split)

    monkeypatch.setattr("decision_agent.evaluate", spy_evaluate)

    run_agent(data, config, max_retries=3)

    test_calls = [s for s in call_splits if s == "test"]
    val_calls = [s for s in call_splits if s == "val"]

    assert len(test_calls) == 1, f"Se evaluó test {len(test_calls)} veces, debería ser exactamente 1"
    assert len(val_calls) == 3, f"Se evaluó val {len(val_calls)} veces, debería ser 3 (una por intento)"