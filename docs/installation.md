# Installation Guide

> **Current Status — `0.1.0` (Phases 1–16 Complete):**
> MetrivaAI includes the complete Core Engine, Python SDK (`import metriva`), CLI (`metriva`), Universal Vision/NLP/Time Series engine, Local Agent (`metriva agent`), SQLite persistence, and Web Platform (`web/backend` & `web/frontend`).

---

## Prerequisites

- **Python**: `>= 3.10` (tested in CI on Python 3.10, 3.11, 3.12, and 3.13)
- **Git**: Any modern version
- **Supported Platforms**: Windows and Linux (macOS expected to work for standard Python workflows)

---

## Development Installation (Phase 1)

1. Clone the repository:

```bash
git clone https://github.com/SachinGola01/metriva-ai.git
cd metriva-ai
```

2. Create and activate a virtual environment:

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install the package in editable mode with development tools:

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

4. Verify the Phase 1 installation:

```bash
python -c "import metriva; print(metriva.__version__)"
pytest
```

---

## Base & Optional Dependency Groups

MetrivaAI keeps its core installation lightweight (`pydantic>=2.0`, `numpy>=1.26`, `scikit-learn>=1.4`, `typer`, `rich`) so developers are never forced to install heavy deep learning frameworks or web UI servers unless needed. Optional features and framework adapters live in `[project.optional-dependencies]` inside `pyproject.toml`:

| Extra | Status | Purpose |
| --- | --- | --- |
| `metriva-ai[yaml]` | **Available (Phase 2)** | Optional `PyYAML` support for loading `.yaml`/`.yml` configuration files |
| `metriva-ai[dev]` | **Available (Phase 1–2)** | Testing, linting, type-checking, YAML support, and build tools |
| `metriva-ai[core]` | Planned | Tabular data utilities (`numpy`, `pandas`) |
| `metriva-ai[cli]` | Planned | Terminal CLI (`metriva`) with rich output |
| `metriva-ai[sklearn]` | Planned | `scikit-learn` adapter support |
| `metriva-ai[torch]` | Planned | PyTorch model adapter support |
| `metriva-ai[tensorflow]` | Planned | TensorFlow / Keras adapter support |
| `metriva-ai[xgboost]` | Planned | XGBoost adapter support |
| `metriva-ai[lightgbm]` | Planned | LightGBM adapter support |
| `metriva-ai[onnx]` | Planned | ONNX Runtime adapter support |
| `metriva-ai[explainability]` | **Available** | Extended explainability backends (e.g., SHAP) |
| `metriva-ai[web]` | **Available (Phase 15)** | Local Agent & FastAPI Web backend runtime (`fastapi`, `uvicorn`, `httpx`, `python-multipart`) |

Also install Node.js (`>=20`) when developing or building `web/frontend`:

```bash
cd web/frontend
npm install
npm test
npm run build
```
