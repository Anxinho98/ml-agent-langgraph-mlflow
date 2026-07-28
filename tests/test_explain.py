"""
Tests de src/explain.py: el punto crítico es que el pipeline NUNCA se rompa
por culpa del LLM, sin importar si está desactivado, no instalado, o inalcanzable.
"""

from __future__ import annotations

from explain import build_explanation


def _fake_state(decision: str = "promote") -> dict:
    return {
        "decision": decision,
        "history": [
            {"attempt": 1, "metric": "rmse", "value": 0.55, "threshold": 0.6, "passed": True},
        ],
        "eval_result": type(
            "FakeEval", (), {"metrics": {"rmse": 0.55, "mae": 0.4, "r2": 0.8}}
        )(),
        "test_eval_result": type(
            "FakeEval", (), {"metrics": {"rmse": 0.5, "mae": 0.38, "r2": 0.82}}
        )(),
    }


def test_llm_disabled_returns_fallback_without_error_mention():
    """Con llm.enabled=False, el fallback debe ser limpio (sin mencionar ningún error)."""
    state = _fake_state()
    config = {"llm": {"enabled": False}, "decision": {}, "dataset": {}}

    explanation = build_explanation(state, config)

    assert "promote" in explanation
    assert "Error" not in explanation


def test_llm_enabled_but_unreachable_falls_back_gracefully():
    """
    Con llm.enabled=True pero un host inalcanzable, build_explanation NO debe
    lanzar ninguna excepción: debe devolver el fallback con el error anotado.
    Esto es lo más importante de todo el módulo: el LLM nunca debe poder
    romper el pipeline entero.
    """
    state = _fake_state()
    config = {
        "llm": {"enabled": True, "model": "modelo-inexistente", "host": "http://localhost:1"},
        "decision": {"metric": "rmse", "threshold": 0.6, "direction": "minimize"},
        "dataset": {"name": "test", "problem_type": "regression"},
    }

    explanation = build_explanation(state, config)  # no debe lanzar

    assert "promote" in explanation
    assert isinstance(explanation, str)
    assert len(explanation) > 0


def test_fallback_mentions_test_metrics_when_available():
    """El fallback debe incluir las métricas de test si están disponibles en el estado."""
    state = _fake_state()
    config = {"llm": {"enabled": False}, "decision": {}, "dataset": {}}

    explanation = build_explanation(state, config)

    assert "0.5" in explanation  # test rmse