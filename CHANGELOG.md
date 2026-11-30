# Changelog

All notable changes to **MetrivaAI** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Planned: Phase 2+ core domain models, adapter interfaces, evaluation metrics, CLI, SDK, AI engines, Local Agent, and Web Platform.

## [0.1.0] - 2026-11-30

### Added
- Established the Phase 1 project foundation and three-interface architecture (CLI, Python SDK, Web Platform) backed by a shared Core Engine.
- Configured Python `src`-layout package structure (`metriva-ai` / `import metriva`) in `pyproject.toml` with optional framework integration groups and `dev` tooling (`pytest`, `ruff`, `mypy`, `build`).
- Created package namespace skeletons across all core architectural layers under `src/metriva/`.
- Added `web/frontend/`, `web/backend/`, `examples/`, and categorized `tests/` directories.
- Authored foundational documentation: `README.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/architecture.md`, `docs/installation.md`, `docs/development.md`, `docs/security.md`, `docs/roadmap.md`, and `docs/decisions/ADR-001-shared-core-engine.md`.
- Added `.gitattributes` for cross-platform line-ending consistency and GitHub Actions CI workflow (`.github/workflows/tests.yml`).
- Added initial unit and repository-structure validation tests under `tests/`.

### Changed
- Removed premature `metriva` console script entry point from `pyproject.toml` until `metriva.cli.main` is implemented; kept base dependencies lightweight (`dependencies = []`) and moved future framework integrations to optional extras.
