"""Isolated project environment regression tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cortexroute


def test_project_imports_and_prefix_are_isolated() -> None:
    assert sys.prefix != sys.base_prefix
    assert Path(sys.prefix).name == ".venv"

    package = Path(cortexroute.__file__).resolve()
    assert "site-packages" in package.parts or "src" in package.parts


def test_unapproved_scientific_packages_are_not_inherited() -> None:
    # scikit-learn/numpy/scipy are approved Stage 7 dependencies.
    # streamlit/plotly/pandas are approved Stage 11 dashboard dependencies.
    for forbidden in ("sqlalchemy",):
        assert importlib.util.find_spec(forbidden) is None
