# Installation Guide

> **Current Status — Phase 1 (`0.1.0` Pre-Alpha):**
> MetrivaAI is in its architectural foundation phase. Installing the package currently provides only the `metriva` namespace skeleton and version metadata for development and testing. CLI commands, SDK evaluation APIs, adapters, AI engines, and the Web Platform are **not yet implemented**.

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

## Planned Optional Dependency Groups

MetrivaAI keeps its base installation lightweight so developers are never forced to install heavy ML frameworks they do not use. Future phases will populate optional extras defined in `pyproject.toml`:

| Extra | Intended Purpose (Planned) |
| --- | --- |
| `metriva-ai[core]` | Core runtime schemas and tabular data utilities |
| `metriva-ai[cli]` | Terminal CLI (`metriva`) with rich output |
| `metriva-ai[sklearn]` | `scikit-learn` adapter support |
| `metriva-ai[torch]` | PyTorch model adapter support |
| `metriva-ai[tensorflow]` | TensorFlow / Keras adapter support |
| `metriva-ai[xgboost]` | XGBoost adapter support |
| `metriva-ai[lightgbm]` | LightGBM adapter support |
| `metriva-ai[onnx]` | ONNX Runtime adapter support |
| `metriva-ai[explainability]` | Extended explainability backends (e.g., SHAP) |
| `metriva-ai[web]` | Local Agent / Web backend API runtime |
| `metriva-ai[dev]` | Testing, linting, type-checking, and build tools |

> **CLI Entry Point Notice:** The `metriva` console command is reserved for the CLI implementation phase and is not registered yet in Phase 1 to avoid exposing a broken entry point.
