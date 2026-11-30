# MetrivaAI Development Roadmap (15 Phases)

MetrivaAI is organized into 15 incremental phases, progressing from project foundation to a complete local-first platform across CLI, Python SDK, and Web interfaces.

> **Current Position:** Phase 1 (Project Foundation) and Phase 2 (Core Domain Models, Config & Error System) are complete. Phases 3–15 are planned.

---

| Phase | Title | Status | Primary Scope |
| --- | --- | --- | --- |
| **Phase 1** | **Project Foundation & Architecture** | **Completed** | Repository inspection, `src/` package layout, `pyproject.toml`, documentation, ADR-001, development standards, CI workflow, baseline validation tests. |
| **Phase 2** | **Core Domain Models, Config & Error System** | **Completed** | Pydantic v2 domain contracts, task/framework enums, 4-tier configuration loader with env overrides & optional YAML, `MetrivaError` hierarchy, structured logging, and validation utilities in `metriva.core`. |
| **Phase 3** | **Security Foundations & Safe Artifact Policies** | Planned | Path traversal guards, artifact hashing, format risk classification, unsafe deserialization policies, and secret redaction in `metriva.security`. |
| **Phase 4** | **Model Adapter Layer & Scikit-Learn Adapter** | Planned | Framework-agnostic `ModelAdapter` protocol, registry, capability inspection, and reference `scikit-learn` adapter in `metriva.adapters`. |
| **Phase 5** | **Data Quality & Dataset Validation Engine** | Planned | Schema verification, missingness, duplicate detection, class imbalance, outlier diagnostics, and leakage heuristics in `metriva.data_quality`. |
| **Phase 6** | **Core Model Evaluation Engine** | Planned | Task-aware metrics (classification, regression), calibration analysis, confusion matrices, and slice-level performance in `metriva.evaluation`. |
| **Phase 7** | **Robustness & Stress-Testing Engine** | Planned | Noise injection, feature perturbations, missing-feature stress tests, and boundary sensitivity checks in `metriva.robustness`. |
| **Phase 8** | **Drift Detection & Explainability Engines** | Planned | Covariate/label/prediction drift checks (`metriva.drift`) and global/local feature attribution & slice explanations (`metriva.explainability`). |
| **Phase 9** | **Benchmarking, Local Storage & Reporting** | Planned | Baseline vs. candidate comparison gates (`metriva.benchmarking`), local run persistence (`metriva.storage`), and JSON/Markdown/HTML reports (`metriva.reporting`). |
| **Phase 10** | **Python SDK (`metriva.sdk`)** | Planned | Ergonomic Python APIs for evaluating, auditing, and benchmarking models in training scripts, notebooks, and CI tests. |
| **Phase 11** | **CLI (`metriva`)** | Planned | Terminal commands for auditing saved models, inspecting reports, and validating regression gates without modifying user code; registers `metriva` entry point. |
| **Phase 12** | **Extended Framework Adapters** | Planned | Optional adapters for `PyTorch`, `TensorFlow`, `XGBoost`, `LightGBM`, and `ONNX Runtime` with isolated optional extras. |
| **Phase 13** | **AI Recommendation Engine** | Planned | Structured diagnosis of audit findings across metrics, data quality, robustness, drift, and explainability to surface prioritized improvement hypotheses. |
| **Phase 14** | **AI Optimization Engine** | Planned | Controlled experiment execution (calibration, preprocessing, hyperparameter/reweighting trials) with strict holdout validation and honest empirical reporting. |
| **Phase 15** | **MetrivaAI Local Agent & Web Platform** | Planned | Authenticated localhost execution daemon (`metriva.local_agent`), Web Backend (`web/backend`), and interactive Web Dashboard (`web/frontend`) completing the three-interface vision. |

---

## Architectural Guardrails Across All Phases

- **No Duplicate Business Logic**: Every phase builds capabilities into the shared Core Engine first, then exposes them uniformly through SDK, CLI, and Web/Local Agent.
- **Empirical Honesty**: Neither Phase 13 nor Phase 14 will ever promise guaranteed accuracy improvements; candidates are accepted only when measured validation metrics improve under user-defined constraints.
- **Test-Backed Progression**: Each phase ships with unit, integration, and security tests verified in cross-platform CI before the next phase begins.
