# MetrivaAI

**MetrivaAI** is a local-first, AI-powered Machine Learning Model Evaluation, Testing, Recommendation, and Optimization platform.

> **Project Status — Phase 14 (`0.1.0` Pre-Alpha):**
> MetrivaAI has completed Phases 1–14: project foundation & CI, core domain models & 4-tier configuration, the Universal Model Adapter System, the Universal ML Evaluation Engine, Data Quality & Leakage Detection, the Advanced Model Testing Engine, the Production-Ready Python SDK (`import metriva`), the Production-Ready CLI (`metriva`), Overfitting & Underfitting Detection (`metriva.generalization`), Automatic Model Comparison & Benchmarking (`metriva.comparison`, `metriva.benchmarking`), AI-Powered Improvement Advisor & Model Health Score (`metriva.ai`), Interactive Reporting & Dashboards (`metriva.reporting`), Deployment Readiness & Performance Testing (`metriva.deployment`), and **Universal Framework Expansion & Bounded Adversarial Testing** (`metriva.universal` for Vision, NLP, and Time Series). Local Agent and Web Platform features remain **planned**.

---

## Product Vision

Machine learning models often fail silently in production due to hidden data quality defects, distribution drift, brittle edge cases, or uncalibrated decision boundaries. MetrivaAI aims to unify rigorous model auditing with structured AI-assisted diagnosis and controlled optimization experiments—while keeping sensitive models and datasets on the user's machine by default.

### Three Interfaces, One Shared Core Engine

MetrivaAI is architected around **one shared Core Engine** exposed through three first-class product interfaces:

1. **CLI (`metriva`)** *(Implemented — Phase 8)* — Audit, inspect, evaluate, stress-test, explain, and export reports for ML models and datasets directly from the terminal.
2. **Python SDK (`import metriva`)** *(Implemented — Phase 7)* — Embed evaluation suites, data quality & leakage audits, robustness, drift, explainability, and unified model auditing directly inside Python scripts, notebooks, and CI/CD pipelines.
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
| **Robustness** | **Implemented (Phase 6)** | `RobustnessEngine`, `PerturbationAnalyzer`, noise/scaling/masking/missing/categorical/shift scenarios, metric degradation, prediction consistency, probability shift, and `0-100` robustness scoring |
| **Drift Detection** | **Implemented (Phase 6)** | `DriftDetectionEngine` covering data, prediction, and concept drift with PSI, KS two-sample, Chi-square, Jensen-Shannon divergence, missingness drift, and BH/Bonferroni correction |
| **Explainability** | **Implemented (Phase 6)** | `ExplainabilityEngine` providing permutation importance, perturbation sensitivity, model-native attributes, local baseline occlusion, capability reporting, and optional `[explainability]` SHAP integration |
| **Generalization Analysis** | **Implemented (Phase 9)** | `GeneralizationEngine` detecting overfitting, underfitting, good generalization, high variance, generalization gaps, deterministic learning curves, candidate causes, and recommendations |
| **Model Comparison & Benchmarking** | **Implemented (Phase 10)** | `ModelComparisonEngine` and `BenchmarkEngine` comparing models across metrics, generalization, robustness, latency/throughput/footprint, hard business constraints, soft preferences, and winner selection |
| **AI Diagnosis & Health Score** | **Implemented (Phase 11)** | Rule-based `ImprovementAdvisorEngine` (issues, candidate root causes, prioritized actions) and 6-dimension `0-100` `ModelHealthEngine` with honest coverage & `INCONCLUSIVE` safeguards |
| **Reporting, Dashboards & History** | **Implemented (Phase 12)** | Interactive offline HTML dashboards (`report.show()`, `metriva report show`), `html`/`pdf`/`json`/`csv`/`human` exports, multi-model comparison reports, 15 validated charts, and local audit history (`LocalAuditHistoryStore`) |
| **Python SDK** | **Implemented (Phase 7–14)** | `MetrivaClient` (context manager), `evaluate_model`, `audit_model`, `audit_universal_domain`, `run_adversarial_test`, `audit_data_quality`, `run_robustness_test`, `run_perturbation_analysis`, `detect_model_drift`, `explain_model`, `analyze_generalization`, `compare_models`, `assess_deployment`, `generate_recommendations`, `calculate_model_health`, `show_report`, `export_report`, JSON/history DX |
| **CLI (`metriva`)** | **Implemented (Phase 8–14)** | Terminal commands (`metriva model`, `metriva compare`, `metriva deployment`, `metriva advisor`, `metriva health`, `metriva data`, `metriva report show/export/history`, `metriva config`, `metriva doctor`), domain flags (`--domain vision/nlp/time_series`, `--adversarial`), safe artifact handling, documented exit codes |
| **Universal Domain & Adversarial Auditing** | **Implemented (Phase 14)** | `UniversalAuditEngine` (`metriva.universal`) adding Vision (`image_classification`, `object_detection` IoU/mAP), NLP (`text_classification`, `sentiment_analysis`, meaning-preserving vs noise lexical robustness), Time Series (`time_series_forecasting`, `time_series_anomaly_detection`, temporal ordering & future leakage), and honest empirical non-certifying adversarial probes (`is_formal_certification=False`) |
| **Local Agent & Web** | Planned | Browser dashboard communicating locally with the MetrivaAI Local Agent |

---

## Installation Status

MetrivaAI is **under development (Phase 12: `0.1.0`)**. Core runtime dependencies remain lightweight (`pydantic>=2.0`, `numpy>=1.26`, `scikit-learn>=1.4`, `typer`, `rich`); heavy ML frameworks, optional explainability (`[explainability]`), and optional PDF export (`[reporting]` / `[pdf]` with `reportlab>=4.0`) remain optional.

```bash
git clone https://github.com/SachinGola01/metriva-ai.git
cd metriva-ai
pip install -e ".[dev]"
metriva --help
```

See [docs/installation.md](docs/installation.md) and [docs/cli.md](docs/cli.md) for setup and CLI details.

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
- [Advanced Model Testing](docs/advanced-model-testing.md)
- [Overfitting & Underfitting Detection](docs/generalization-analysis.md)
- [Automatic Model Comparison](docs/model-comparison.md)
- [Improvement Advisor & Model Health Score](docs/improvement-advisor.md)
- [Reporting & Interactive Dashboard](docs/reporting-and-dashboard.md)
- [Deployment Readiness & Performance Testing](docs/deployment-readiness.md)
- [Universal Framework Expansion & Adversarial Testing](docs/universal-framework-support.md)
- [Python SDK Guide](docs/python-sdk.md)
- [CLI Reference](docs/cli.md)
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
