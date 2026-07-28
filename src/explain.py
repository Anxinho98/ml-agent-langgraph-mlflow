"""
Módulo de explicación con LLM.

Genera un resumen en lenguaje natural de lo que hizo el agente de decisión:
por qué promovió el modelo, o por qué lo rechazó tras agotar los reintentos.

Principio de diseño importante: el LLM NUNCA decide nada. La decisión
(promote / retrain / reject_max_retries) ya se tomó de forma determinista en
decision_agent.py, comparando la métrica contra un umbral numérico. Este
módulo solo se ejecuta DESPUÉS, como una capa de comunicación — si el LLM
fallara o no estuviera disponible, el pipeline entero seguiría siendo
reproducible y correcto, solo perderíamos el resumen en texto.

Por eso build_explanation nunca lanza una excepción hacia arriba: si algo
falla (Ollama no está corriendo, el modelo no está descargado, etc.), se
devuelve un mensaje de fallback en vez de romper el pipeline.
"""

from __future__ import annotations

from typing import Any

import ollama


def _build_prompt(state: dict[str, Any], config: dict[str, Any]) -> str:
    """Construye el prompt con el contexto de la decisión ya tomada."""
    decision_cfg = config["decision"]
    dataset_cfg = config["dataset"]

    history_lines = []
    for attempt in state["history"]:
        status = "PASA" if attempt["passed"] else "no pasa"
        history_lines.append(
            f"  - Intento {attempt['attempt']}: {attempt['metric']}={attempt['value']:.4f} "
            f"(umbral={attempt['threshold']}) -> {status}"
        )
    history_text = "\n".join(history_lines)

    eval_result = state["eval_result"]
    metrics_text = ", ".join(f"{k}={v:.4f}" for k, v in eval_result.metrics.items())

    test_eval_result = state.get("test_eval_result")
    test_metrics_text = (
        ", ".join(f"{k}={v:.4f}" for k, v in test_eval_result.metrics.items())
        if test_eval_result
        else "no disponibles"
    )

    return f"""Eres un asistente que explica, en 3-4 frases y en lenguaje claro (no técnico),
el resultado de un pipeline automático de Machine Learning a alguien que no es data scientist.

Contexto:
- Dataset: {dataset_cfg['name']} ({dataset_cfg['problem_type']})
- Métrica de decisión: {decision_cfg['metric']} (dirección: {decision_cfg.get('direction', 'minimize')}, umbral: {decision_cfg['threshold']})
- Historial de intentos del agente (evaluados en un conjunto de VALIDACIÓN, usado para decidir):
{history_text}
- Métricas finales en validación del mejor modelo: {metrics_text}
- Métricas finales en un conjunto de TEST separado, nunca usado para decidir (rendimiento honesto): {test_metrics_text}
- Decisión final del agente: {state['decision']}

Explica en 3-4 frases por qué el agente tomó esa decisión, mencionando el número de intentos
y el valor de la métrica clave en validación, y menciona también brevemente el resultado en test
como el número "real" esperado en datos nuevos. No inventes datos que no estén aquí. No uses jerga innecesaria.
"""


def _fallback_explanation(state: dict[str, Any]) -> str:
    """
    Resumen simple sin LLM, usado si Ollama no está disponible.
    Así el pipeline nunca se rompe por falta del LLM.
    """
    decision = state["decision"]
    attempts = len(state["history"])
    last = state["history"][-1] if state["history"] else None
    test_eval_result = state.get("test_eval_result")

    if last is None:
        return f"Decisión del agente: {decision}. No hay historial de intentos disponible."

    test_note = ""
    if test_eval_result:
        test_metrics_text = ", ".join(f"{k}={v:.4f}" for k, v in test_eval_result.metrics.items())
        test_note = f" Métricas en test (no usadas para decidir): {test_metrics_text}."

    return (
        f"Decisión del agente: {decision}, tras {attempts} intento(s). "
        f"Última métrica en validación: {last['metric']}={last['value']:.4f} "
        f"(umbral: {last['threshold']})." + test_note +
        " [Nota: explicación generada sin LLM, Ollama no estaba disponible]"
    )


def build_explanation(state: dict[str, Any], config: dict[str, Any]) -> str:
    """
    Genera la explicación en lenguaje natural de la decisión del agente.
    Si llm.enabled es False en la config, o si Ollama falla por cualquier
    motivo, devuelve un fallback determinista en vez de propagar el error.
    """
    llm_cfg = config.get("llm", {})

    if not llm_cfg.get("enabled", False):
        return _fallback_explanation(state)

    model = llm_cfg.get("model", "llama3.2")
    host = llm_cfg.get("host", "http://localhost:11434")

    try:
        client = ollama.Client(host=host)
        prompt = _build_prompt(state, config)
        response = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response["message"]["content"].strip()
        return text if text else _fallback_explanation(state)
    except Exception as exc:
        fallback = _fallback_explanation(state)
        return f"{fallback} [Error al llamar a Ollama: {exc}]"