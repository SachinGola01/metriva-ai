"""Unit tests verifying Phase 1 package metadata and subpackage import integrity."""

from __future__ import annotations

import importlib

import pytest

import metriva
from metriva import _version

EXPECTED_SUBPACKAGES = (
    "sdk",
    "cli",
    "core",
    "adapters",
    "evaluation",
    "data_quality",
    "robustness",
    "drift",
    "explainability",
    "benchmarking",
    "ai",
    "reporting",
    "security",
    "storage",
    "local_agent",
    "universal",
)


@pytest.mark.unit
def test_package_version_metadata() -> None:
    """Verify package version constants are consistent and well-formed."""
    assert metriva.__version__ == _version.__version__
    assert metriva.__version_info__ == _version.__version_info__
    assert metriva.__version__ == "0.1.0"
    assert metriva.__version_info__ == (0, 1, 0)


@pytest.mark.unit
@pytest.mark.parametrize("subpackage", EXPECTED_SUBPACKAGES)
def test_subpackage_imports_cleanly(subpackage: str) -> None:
    """Verify every Phase 1 architectural subpackage imports without errors."""
    module = importlib.import_module(f"metriva.{subpackage}")
    assert module.__name__ == f"metriva.{subpackage}"
    assert module.__doc__ is not None
    assert len(module.__doc__.strip()) > 0
