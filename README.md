# MetrivaAI

**MetrivaAI** is a local-first, AI-powered Machine Learning Model Evaluation, Testing, Recommendation, and Optimization platform.

> **Project Status — Phase 5 (`0.1.0` Pre-Alpha):**
> MetrivaAI has completed Phases 1–5: project foundation & CI, core domain models & 4-tier configuration, the Universal Model Adapter System, the Universal ML Evaluation Engine (`EvaluationEngine`, `MetricRegistry`, classification/regression/clustering metrics, confusion matrices, and probability calibration), and the Data Quality & Leakage Detection Engine (`DataQualityEngine`, dataset profiling, missingness, duplicates, outliers, imbalance, collinearity, 5 leakage checks, and configurable `DataQualityScore`). Robustness, drift, explainability, hardened artifact loading, CLI commands, Python SDK `audit()`, AI engines, Local Agent, and Web Platform features remain **planned**.

---

## Product Vision

Machine learning models often fail silently in production due to hidden data quality defects, distribution drift, brittle edge cases, or uncalibrated decision boundaries. MetrivaAI aims to unify rigorous model auditing with structured AI-assisted diagnosis and controlled optimization experiments—while keeping sensitive models and datasets on the user's machine by default.

### Three Interfaces, One Shared Core Engine

MetrivaAI is architected around **one shared Core Engine** exposed through three first-class product interfaces:

1. **CLI (`metriva`)** *(Planned)* — Audit, test, and optimize saved ML models directly from the terminal without modifying project source code.
2. **Python SDK (`import metriva`)** *(Planned)* — Embed evaluation suites, robustness checks, and optimization workflows directly inside Python training and CI/CD pipelines.
3. **Web Platform & Local Agent** *(Planned)* — Inspect evaluation reports, manage datasets/models, review AI recommendations, and launch local optimization experiments from a browser dashboard communicating with a secure **MetrivaAI Local Agent**.

All three interfaces invoke the same Core Engine pipelines so results, schemas, and security guarantees remain identical across terminal, code, and browser workflows.

---

## Core Architectural Principles

- **Local-First Execution**: Model evaluation, data processing, and optimization run locally on the user's machine by default.
- **Shared Core Engine**: Business logic lives in the Core Engine, never duplicated across CLI, SDK, or Web handlers (see [ADR-001](docs/decisions/ADR-001-shared-core-engine.md)).
- **Two-Part AI Architecture** *(Planned)*:
  - **AI Recommendation Engine**: Diagnoses failure modes, metric weaknesses, data issues, and robustness gaps, and proposes actionable improvements.
  - **AI Optimization Engine**: Executes controlled, reproducible experiments and validates candidate models against baseline criteria.
  - **Empirical Honesty**: MetrivaAI never promises guaranteed accuracy improvements; every candidate is validated against measured metrics and constraints.
- **Lightweight Base Installation**: Heavy ML frameworks are never mandatory dependencies and will be supported via isolated optional adapter extras.

---

## Current & Planned Capabilities

| Domain | Status | Scope |
| --- | --- | --- |
| **Core Contracts & Config** | **Implemented (Phase 2)** | Validated Pydantic v2 domain models, 4-tier config loader, `MetrivaError` hierarchy, secret-safe structured logging |
| **Model Adapters** | **Implemented (Phase 3)** | `BaseModelAdapter`, `ModelCapabilities`, `AdapterRegistry`, in-memory adapters (`scikit-learn`, `XGBoost`, `LightGBM`, `PyTorch`, `TensorFlow`, `ONNX`, `Custom`), and safe non-deserializing artifact inspection |
| **Security & Isolation** | Planned | Safe model deserialization, workspace path guards, and execution isolation |
| **Evaluation** | **Implemented (Phase 4)** | `EvaluationEngine`, extensible `MetricRegistry`, classification (binary/multiclass/multilabel + confusion matrix), regression, clustering, and probability calibration (Brier, Log Loss, ECE) |
| **Data Quality** | **Implemented (Phase 5)** | `DataQualityEngine`, dataset profiling, missingness, duplicate rows/columns, IQR/Z-score/MAD outliers, class imbalance, collinearity, 5 leakage checks (target, identifier, train/test, temporal, metadata), and weighted `DataQualityScore` |
| **Robustness** | Planned | Perturbation testing, noise sensitivity, boundary stress tests, and invariance checks |
| **Drift Detection** | Planned | Covariate, label, and prediction drift comparisons between reference and target datasets |
| **Explainability** | Planned | Global and local feature attribution, permutation importance, and slice explanations |
| **Benchmarking** | Planned | Baseline comparisons, latency/memory profiling, and candidate regression gates |
| **AI Diagnosis & Optimization** | Planned | Structured weakness diagnosis, experiment planning, and controlled candidate validation |
| **Reporting & Storage** | Planned | Reproducible JSON/HTML/Markdown audit reports and local experiment artifact tracking |
| **CLI, SDK & Local Agent / Web** | Planned | Terminal commands (`metriva`), `metriva.audit()`, and browser dashboard via Local Agent |

---

## Installation Status

MetrivaAI is **under development (Phase 5: `0.1.0`)**. Core runtime dependencies remain lightweight (`pydantic>=2.0`, `numpy>=1.26`, `scikit-learn>=1.4`); heavy ML framework integrations stay optional (`[xgboost]`, `[lightgbm]`, `[pytorch]`, `[tensorflow]`, `[onnx]`, `[all]`).

```bash
git clone https://github.com/SachinGola01/metriva-ai.git
cd metriva-ai
pip install -e ".[dev]"
```

> **Note:** The `metriva` CLI command is reserved for the future CLI phase and is intentionally not registered until `metriva.cli.main` is implemented.

See [docs/installation.md](docs/installation.md) for development setup details.

---

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Core Domain Models](docs/core-domain-models.md)
- [Configuration Reference](docs/configuration-reference.md)
- [Error Handling & Logging](docs/error-handling.md)
- [Model Adapter Architecture](docs/model-adapter-architecture.md)
- [Supported Frameworks](docs/supported-frameworks.md)
- [Custom Adapter Guide](docs/custom-adapter-guide.md)
- [Artifact Format Support](docs/artifact-format-support.md)
- [Evaluation Engine](docs/evaluation-engine.md)
- [Data Quality & Leakage Detection](docs/data-quality-and-leakage.md)
- [Classification Metrics](docs/classification-metrics.md)
- [Regression Metrics](docs/regression-metrics.md)
- [Clustering Metrics](docs/clustering-metrics.md)
- [Probability & Calibration](docs/probability-and-calibration.md)
- [Development Roadmap (15 Phases)](docs/roadmap.md)
- [Installation Guide](docs/installation.md)
- [Development Standards](docs/development.md)
- [Security Architecture](docs/security.md)
- [ADR-001: Shared Core Engine](docs/decisions/ADR-001-shared-core-engine.md)

---

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/development.md](docs/development.md) before submitting pull requests.

## Security

Please review [SECURITY.md](SECURITY.md) and [docs/security.md](docs/security.md) for vulnerability reporting and local-first security guidelines.

## License

MetrivaAI is released under the [MIT License](LICENSE).
