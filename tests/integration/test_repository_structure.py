"""Integration tests verifying Phase 1 repository structure and pyproject configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import metriva

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_pyproject_configuration() -> None:
    """Verify pyproject.toml metadata, lightweight base deps, and reserved CLI state."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]

    assert project["name"] == "metriva-ai"
    assert project["version"] == metriva.__version__
    assert project["requires-python"] == ">=3.10"

    # Base installation must remain lightweight and avoid heavy ML frameworks.
    base_deps = [dep.lower() for dep in project.get("dependencies", [])]
    for forbidden in ("torch", "tensorflow", "tensorflow-cpu"):
        assert all(not dep.startswith(forbidden) for dep in base_deps)

    # Verify registered CLI console script entry point matches Phase 8 module.
    scripts = project.get("scripts", {})
    assert scripts.get("metriva") == "metriva.cli.main:app"

    optional_deps = project.get("optional-dependencies", {})
    assert "dev" in optional_deps
    assert "sklearn" in optional_deps
    assert "torch" in optional_deps
    assert "tensorflow" in optional_deps


@pytest.mark.integration
def test_phase_one_required_paths_exist() -> None:
    """Verify all Phase 1 target directories and core documentation files exist."""
    expected_files = (
        "README.md",
        "LICENSE",
        ".gitignore",
        ".gitattributes",
        "pyproject.toml",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "src/metriva/py.typed",
        "docs/architecture.md",
        "docs/installation.md",
        "docs/development.md",
        "docs/security.md",
        "docs/roadmap.md",
        "docs/decisions/ADR-001-shared-core-engine.md",
        ".github/workflows/tests.yml",
    )
    for rel_path in expected_files:
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing expected file: {rel_path}"
        assert path.stat().st_size > 0, f"Unexpected empty file: {rel_path}"

    expected_dirs = (
        "web/frontend",
        "web/backend",
        "examples",
        "tests/unit",
        "tests/integration",
        "tests/sdk",
        "tests/cli",
        "tests/ai",
        "tests/web",
        "tests/security",
    )
    for rel_dir in expected_dirs:
        path = REPO_ROOT / rel_dir
        assert path.is_dir(), f"Missing expected directory: {rel_dir}"
