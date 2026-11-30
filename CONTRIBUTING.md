# Contributing to MetrivaAI

Thank you for your interest in contributing to **MetrivaAI**.

MetrivaAI is currently in **Phase 1 (Project Foundation & Architecture)**. Contributions should align with the project's local-first principles, clean modular boundaries, and shared Core Engine design.

## Architectural Principles

1. **One Shared Core Engine**: All evaluation, testing, diagnosis, and optimization workflows live in the Core Engine. The CLI, Python SDK, and Web Platform (via Local Agent) are thin interfaces over the same core contracts.
2. **Local-First Execution**: Model loading, dataset evaluation, and optimization run on the user's machine by default.
3. **No Guaranteed Accuracy Claims**: AI recommendations and optimization experiments must report empirical, reproducible metrics and never promise guaranteed accuracy gains.
4. **Lightweight Base Package**: Never add heavy ML frameworks (e.g., PyTorch, TensorFlow) as mandatory base dependencies. Integrate frameworks through optional adapters.

## Development Setup

```bash
git clone https://github.com/SachinGola01/metriva-ai.git
cd metriva-ai
python -m venv .venv
```

Activate your virtual environment:

- **Windows (PowerShell)**: `.venv\Scripts\Activate.ps1`
- **Linux / macOS**: `source .venv/bin/activate`

Install in editable mode with development dependencies:

```bash
pip install -e ".[dev]"
```

See [docs/installation.md](docs/installation.md) and [docs/development.md](docs/development.md) for full details.

## Code Quality Standards

Before opening a pull request, ensure all checks pass locally:

```bash
ruff check src tests
mypy src
pytest
python -m build
```

All code must adhere to:

- Python 3.10+ compatibility and full type hints (`mypy --strict`).
- Clear module responsibilities with no circular imports.
- Small, single-purpose functions and meaningful custom exceptions.
- Cross-platform path handling (`pathlib.Path`) supporting both Windows and Linux.
- Docstrings on all public modules, classes, and functions.
- Zero hardcoded secrets, credentials, or private datasets in commits.

## Pull Request Workflow

1. Fork the repository or create a feature branch from `main`.
2. Keep pull requests focused on a single phase objective or bug fix.
3. Add or update unit/integration tests for any behavioral change.
4. Update relevant documentation (`docs/`, `README.md`, or `CHANGELOG.md`).
5. Ensure CI checks pass on both Linux and Windows runners.
