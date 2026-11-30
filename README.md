# MetrivaAI

**MetrivaAI** is a local-first, AI-powered Machine Learning Model Evaluation, Testing, Recommendation, and Optimization platform.

> **Project Status — Phase 1 (Foundation & Architecture):**
> MetrivaAI is currently under active early development. Only the repository foundation, package layout, architectural specifications, and baseline validation tests exist in this phase. Model evaluation, CLI commands, SDK workflows, AI engines, Local Agent, and Web Platform features are **planned** and not yet implemented.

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

## Planned Capabilities

| Domain | Planned Scope |
| --- | --- |
| **Model Adapters** | Framework-agnostic adapters for `scikit-learn`, `PyTorch`, `TensorFlow`, `XGBoost`, `LightGBM`, and `ONNX` |
| **Evaluation** | Task-aware metrics (classification, regression, ranking), calibration, slice analysis, and error breakdowns |
| **Data Quality** | Missingness, schema validation, leakage heuristics, class imbalance, and duplicate/outlier checks |
| **Robustness** | Perturbation testing, noise sensitivity, boundary stress tests, and invariance checks |
| **Drift Detection** | Covariate, label, and prediction drift comparisons between reference and target datasets |
| **Explainability** | Global and local feature attribution, permutation importance, and slice explanations |
| **Benchmarking** | Baseline comparisons, latency/memory profiling, and candidate regression gates |
| **AI Diagnosis & Optimization** | Structured weakness diagnosis, experiment planning, and controlled candidate validation |
| **Reporting & Storage** | Reproducible JSON/HTML/Markdown audit reports and local experiment artifact tracking |
| **Security & Local Agent** | Safe model-loading policies, job isolation, and authenticated localhost browser-to-agent execution |

---

## Installation Status

MetrivaAI is **under development (Phase 1: `0.1.0`)**. The Python package structure is installable for development and architecture validation, while runtime features are still being built across Phases 2–15.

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
