"""
Dashboard de monitorización del ML Agent.

Consulta los runs registrados en MLflow (vía su API de tracking, no accede
a la base de datos directamente) y los presenta de forma visual: KPIs,
evolución de la métrica de decisión, historial de runs, la explicación del
LLM del último run, y las versiones del modelo en el Model Registry.

Se ejecuta con:
    streamlit run dashboard.py -- --config configs/california_housing.yaml

O usando la variable de entorno (más cómodo si vas a relanzarlo seguido):
    CONFIG_PATH=configs/california_housing.yaml streamlit run dashboard.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ingest import load_config  # noqa: E402

st.set_page_config(page_title="ML Agent Dashboard", page_icon="🤖", layout="wide")

CONFIG_PATH = os.environ.get("CONFIG_PATH", "configs/california_housing.yaml")


@st.cache_data(ttl=30)
def load_runs(tracking_uri: str, experiment_name: str) -> pd.DataFrame:
    """Trae todos los runs del experimento, más recientes primero."""
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        return pd.DataFrame()
    return mlflow.search_runs(experiment_ids=[experiment.experiment_id], order_by=["start_time DESC"])


@st.cache_data(ttl=30)
def load_model_versions(tracking_uri: str, model_name: str) -> list:
    """Trae las versiones registradas del modelo en el Model Registry."""
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    try:
        return client.search_model_versions(f"name='{model_name}'")
    except Exception:
        return []


def _first_available_metric(runs: pd.DataFrame, prefix: str) -> str | None:
    """Detecta qué métrica está presente con el prefijo dado (val_ o test_)."""
    for base in ("rmse", "accuracy", "f1", "mae"):
        candidate = f"metrics.{prefix}{base}"
        if candidate in runs.columns and runs[candidate].notna().any():
            return candidate
    return None


def main() -> None:
    config = load_config(CONFIG_PATH)
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", mlflow_cfg.get("tracking_uri", "http://localhost:5000")
    )
    experiment_name = mlflow_cfg.get("experiment_name", "default")
    model_name = mlflow_cfg.get("registered_model_name")

    st.title("🤖 ML Agent Dashboard")
    st.caption(f"Experimento: `{experiment_name}` · Tracking URI: `{tracking_uri}`")

    if st.button("🔄 Refrescar"):
        st.cache_data.clear()

    runs = load_runs(tracking_uri, experiment_name)

    if runs.empty:
        st.warning(
            f"No hay runs todavía en el experimento '{experiment_name}'. "
            "Corre `python src/mlflow_registry.py --config " + CONFIG_PATH + "` primero."
        )
        return

    val_metric_col = _first_available_metric(runs, "val_")
    test_metric_col = _first_available_metric(runs, "test_")

    # --- KPIs ---
    col1, col2, col3, col4 = st.columns(4)
    total_runs = len(runs)
    promoted = int((runs["tags.agent_decision"] == "promote").sum()) if "tags.agent_decision" in runs else 0
    rejected = (
        int((runs["tags.agent_decision"] == "reject_max_retries").sum())
        if "tags.agent_decision" in runs
        else 0
    )
    last_test_value = runs.iloc[0].get(test_metric_col) if test_metric_col else None

    col1.metric("Total de runs", total_runs)
    col2.metric("Promovidos", promoted)
    col3.metric("Rechazados", rejected)
    col4.metric(
        f"Último {test_metric_col.replace('metrics.test_', '')} en TEST" if test_metric_col else "Última métrica",
        f"{last_test_value:.4f}" if last_test_value is not None else "—",
        help="Rendimiento en el conjunto de test, nunca usado para decidir. Es el número honesto.",
    )

    st.divider()

    # --- Evolución de la métrica en el tiempo (validación, la que usa el agente para decidir) ---
    if val_metric_col:
        st.subheader(f"Evolución de {val_metric_col.replace('metrics.val_', '')} en VALIDACIÓN por run")
        st.caption("Esta es la métrica que el agente usa para decidir promote/retrain, no el test.")
        chart_data = (
            runs[["start_time", val_metric_col]].dropna().sort_values("start_time").set_index("start_time")
        )
        st.line_chart(chart_data)
        st.divider()

    # --- Tabla de runs ---
    st.subheader("Historial de runs")
    candidate_cols = [
        "start_time",
        "tags.agent_decision",
        val_metric_col,
        test_metric_col,
        "params.retries_used",
        "params.attempts_total",
    ]
    display_cols = [c for c in candidate_cols if c and c in runs.columns]
    table = runs[display_cols].rename(
        columns=lambda c: c.replace("metrics.", "").replace("params.", "").replace("tags.", "")
    )
    st.dataframe(table, width='stretch')

    st.divider()

    # --- Explicación del último run ---
    st.subheader("Explicación del último run")
    explanation = runs.iloc[0].get("tags.agent_explanation")
    if explanation:
        st.info(explanation)
    else:
        st.caption("Sin explicación registrada para este run.")

    st.divider()

    # --- Versiones del modelo en el Registry ---
    if model_name:
        st.subheader(f"Versiones registradas de `{model_name}`")
        versions = load_model_versions(tracking_uri, model_name)
        if versions:
            versions_df = pd.DataFrame(
                [
                    {"Versión": v.version, "Stage": v.current_stage, "Run ID": v.run_id}
                    for v in sorted(versions, key=lambda v: -int(v.version))
                ]
            )
            st.dataframe(versions_df, width='stretch')
        else:
            st.caption("Aún no hay versiones registradas.")


if __name__ == "__main__":
    main()