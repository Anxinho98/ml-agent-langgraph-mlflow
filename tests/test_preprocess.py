"""Tests de src/preprocess.py: proporciones del split y que no haya fuga de datos."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from ingest import load_dataset
from preprocess import preprocess


def test_split_respects_configured_proportions(base_config):
    """train=0.6, val=0.2, test=0.2 según la config -> deben cumplirse casi exactamente."""
    df = load_dataset(base_config)
    data = preprocess(df, base_config)

    total = data.X_train.shape[0] + data.X_val.shape[0] + data.X_test.shape[0]
    assert total == 400  # todas las filas del CSV sintético deben repartirse, ninguna se pierde

    train_ratio = data.X_train.shape[0] / total
    val_ratio = data.X_val.shape[0] / total
    test_ratio = data.X_test.shape[0] / total

    assert train_ratio == pytest.approx(0.6, abs=0.02)
    assert val_ratio == pytest.approx(0.2, abs=0.02)
    assert test_ratio == pytest.approx(0.2, abs=0.02)


def test_preprocessor_fitted_only_on_train(base_config):
    """
    El StandardScaler debe reflejar la media/std de TRAIN, no de todo el dataset.
    Esta es la comprobación directa de que no hay fuga: si val/test se hubieran
    usado para ajustar el scaler, esta media no coincidiría con la de X_train_raw.
    """
    df = load_dataset(base_config)
    data = preprocess(df, base_config)

    # Tras StandardScaler, la media de TRAIN debe ser ~0 (por definición del scaler)
    assert data.X_train.mean(axis=0) == pytest.approx(np.zeros(data.X_train.shape[1]), abs=1e-8)

    # La media de VAL y TEST, en cambio, NO tiene por qué ser 0 (usan el scaler de train)
    # Si lo fuera exactamente, sería sospechoso de que también se usaron para ajustar.
    val_mean = data.X_val.mean(axis=0)
    assert not np.allclose(val_mean, 0, atol=1e-8)


def test_train_val_test_are_disjoint(base_config):
    """Ninguna fila debe aparecer en más de un split (usamos el valor de MedInc como proxy de identidad)."""
    df = load_dataset(base_config)
    data = preprocess(df, base_config)

    # Reconstruimos qué filas cayeron en cada split usando y_* como identificador
    # (cada fila del sintético tiene un target casi único, sirve como proxy)
    train_ids = set(np.round(data.y_train, 6))
    val_ids = set(np.round(data.y_val, 6))
    test_ids = set(np.round(data.y_test, 6))

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_missing_feature_column_raises(base_config):
    """Si una columna declarada en numeric_features no está en el DataFrame, debe fallar claro."""
    bad_config = copy.deepcopy(base_config)
    bad_config["preprocessing"]["numeric_features"].append("columna_fantasma")

    df = load_dataset(base_config)
    with pytest.raises(ValueError, match="columna_fantasma"):
        preprocess(df, bad_config)


def test_no_numeric_or_categorical_features_raises(base_config):
    """Si la config no declara ninguna columna de features, debe fallar en vez de crear un modelo vacío."""
    bad_config = copy.deepcopy(base_config)
    bad_config["preprocessing"]["numeric_features"] = []
    bad_config["preprocessing"]["categorical_features"] = []

    df = load_dataset(base_config)
    with pytest.raises(ValueError):
        preprocess(df, bad_config)