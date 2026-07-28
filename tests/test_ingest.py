"""Tests de src/ingest.py: validación de config y carga de datos."""

from __future__ import annotations

import copy

import pytest
from ingest import _validate_config, load_dataset


def test_valid_config_passes_validation(base_config):
    """Una config bien formada no debe lanzar ninguna excepción."""
    _validate_config(base_config)  # no debe lanzar


def test_missing_top_level_section_raises(base_config):
    """Si falta una sección obligatoria (ej. 'decision'), debe fallar con un mensaje claro."""
    bad_config = copy.deepcopy(base_config)
    del bad_config["decision"]

    with pytest.raises(ValueError, match="decision"):
        _validate_config(bad_config)


def test_invalid_problem_type_raises(base_config):
    """problem_type debe ser 'regression' o 'classification', no cualquier string."""
    bad_config = copy.deepcopy(base_config)
    bad_config["dataset"]["problem_type"] = "algo_invalido"

    with pytest.raises(ValueError, match="problem_type"):
        _validate_config(bad_config)


def test_invalid_source_raises(base_config):
    """dataset.source debe ser 'sklearn' o 'csv'."""
    bad_config = copy.deepcopy(base_config)
    bad_config["dataset"]["source"] = "ftp"

    with pytest.raises(ValueError, match="source"):
        _validate_config(bad_config)


def test_csv_source_without_path_raises(base_config):
    """Si source='csv', dataset.path es obligatorio."""
    bad_config = copy.deepcopy(base_config)
    bad_config["dataset"]["path"] = None

    with pytest.raises(ValueError, match="path"):
        _validate_config(bad_config)


def test_load_dataset_from_csv_returns_expected_shape(base_config):
    """Cargar el CSV sintético debe devolver un DataFrame con la columna target incluida."""
    df = load_dataset(base_config)

    assert len(df) == 400
    assert "MedHouseVal" in df.columns
    assert "MedInc" in df.columns


def test_load_dataset_missing_target_column_raises(base_config):
    """Si target_column no existe en el CSV, debe fallar con un mensaje claro."""
    bad_config = copy.deepcopy(base_config)
    bad_config["dataset"]["target_column"] = "columna_que_no_existe"

    with pytest.raises(ValueError, match="columna_que_no_existe"):
        load_dataset(bad_config)