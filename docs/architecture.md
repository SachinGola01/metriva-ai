# MetrivaAI Architecture

> **Status:** Phase 13 (Core Contracts, Adapters, Evaluation, Data Quality & Leakage, Advanced Model Testing, Python SDK, Production CLI, Overfitting/Underfitting Detection, Automatic Model Comparison, AI Improvement Advisor / Model Health Score, Interactive Reporting / Dashboards / Audit History & Deployment Readiness Implemented). `metriva.core`, `metriva.adapters`, `metriva.evaluation`, `metriva.data_quality`, `metriva.robustness`, `metriva.drift`, `metriva.explainability`, `metriva.generalization`, `metriva.benchmarking`, `metriva.comparison`, `metriva.deployment`, `metriva.ai` (advisor & health), `metriva.advanced_testing`, `metriva.sdk`, `metriva.reporting`, and `metriva.cli` are implemented; AI optimization runner, hardened security sandbox, Local Agent, and Web services remain **planned** for future phases.

## 1. Architectural Overview

MetrivaAI is built around a **local-first**, **single-core** platform design. Rather than building separate evaluation logic for terminal users, Python developers, and browser users, MetrivaAI exposes **three product interfaces** backed by **one shared Core Engine**.

```mermaid
flowchart TB
    subgraph Interfaces["Product Interfaces (Thin Entry Points)"]
        CLI["CLI (`metriva`)"]
        SDK["Python SDK (`import metriva`)"]
        WEB["Web Platform (`web/frontend` + `web/backend`)"]
    end

    AGENT["MetrivaAI Local Agent (`metriva.local_agent`)<br/>Authenticated localhost job runner"]

    subgraph Core["MetrivaAI Core Engine (`metriva.core`)"]
        ORCH["Pipeline Orchestrator & Contracts"]
        EVAL["Evaluation (`metriva.evaluation`)"]
        DQ["Data Quality (`metriva.data_quality`)"]
        ROB["Robustness (`metriva.robustness`)"]
        DRIFT["Drift Detection (`metriva.drift`)"]
        XAI["Explainability (`metriva.explainability`)"]
        BENCH["Benchmarking (`metriva.benchmarking`)"]
        AI_REC["AI Recommendation Engine (`metriva.ai`)"]
        AI_OPT["AI Optimization Engine (`metriva.ai`)"]
    end

    ADAPT["Model Adapter Layer (`metriva.adapters`)<br/>sklearn · PyTorch · TensorFlow · XGBoost · LightGBM · ONNX"]
    SEC["Security & Isolation (`metriva.security`)"]
    STORE["Local Storage (`metriva.storage`)"]
    REP["Reporting (`metriva.reporting`)"]

    CLI --> ORCH
    SDK --> ORCH
    WEB <-->|"Authenticated Localhost API"| AGENT
    AGENT --> ORCH

    ORCH --> DQ
    ORCH --> ADAPT
    ORCH --> EVAL
    ORCH --> ROB
    ORCH --> DRIFT
    ORCH --> XAI
    ORCH --> BENCH
    ORCH --> AI_REC
    ORCH --> AI_OPT

    ORCH -.-> SEC
    ORCH --> REP
    ORCH --> STORE
```

---

## 2. Three Product Interfaces

### 2.1 CLI (`metriva.cli`)
- **Audience**: ML engineers, DevOps pipelines, and developers auditing saved model artifacts (`*.joblib`, `*.onnx`, `*.pt`, etc.) without editing training code.
- **Role**: Parses CLI flags and configuration files, resolves local paths, invokes Core Engine jobs, and renders terminal summaries or exports reports.
- **Constraint**: Contains zero ML evaluation or optimization business logic.

### 2.2 Python SDK (`metriva.sdk`)
- **Audience**: Data scientists and ML developers integrating MetrivaAI directly inside Python training scripts, notebooks, and automated test suites.
- **Role**: Accepts in-memory model objects or artifact paths alongside in-memory DataFrames/arrays or dataset files, validates inputs into Core Engine request schemas, and returns strongly typed result objects.
- **Constraint**: Shares the exact same Core Engine pipelines, metrics, and report schemas as the CLI and Web Platform.

### 2.3 Web Platform (`web/frontend/` & `web/backend/`)
- **Audience**: Developers and teams who want an interactive browser workspace to inspect audit reports, compare runs, browse AI diagnostics, and manage optimization experiments.
- **Role**:
  - `web/frontend/`: Interactive dashboard for selecting/uploading models and datasets, visualizing metrics/drift/explainability charts, reviewing AI recommendations, and managing experiment runs.
  - `web/backend/`: Coordinates UI sessions, workspace metadata, and job state, delegating compute execution to the user's **MetrivaAI Local Agent** rather than forcing proprietary models onto remote cloud servers.

---

## 3. Shared Core Engine (`metriva.core`)

The Core Engine is the single source of truth for MetrivaAI execution.

### Implemented in Phase 2
- **Canonical Contracts & Schemas (`metriva.core.models`, `metriva.core.enums`)**: Typed Pydantic v2 domain models (`EvaluationConfig`, `ModelMetadata`, `DatasetMetadata`, `AuditConfig`, `AuditResult`, `Recommendation`, `OptimizationExperiment`) and stable string enums (`TaskType`, `FrameworkType`, `ExecutionMode`, `AuditStatus`, etc.) shared across all future interfaces.
- **Centralized Configuration (`metriva.core.config`, `metriva.core.config_loader`)**: 4-tier configuration precedence (programmatic overrides > `METRIVA_*` environment variables > optional YAML/JSON file > built-in local-first defaults).
- **Custom Exception Hierarchy & Structured Logging (`metriva.core.exceptions`, `metriva.core.logging`, `metriva.core.validation`)**: `MetrivaError` exception tree with cause chaining and secret redaction, non-intrusive structured/human logging, and deterministic validation helpers.

### Planned for Future Phases
- **Pipeline Orchestrator**: Deterministic audit and optimization job execution coordinating adapters, evaluation, robustness, drift, explainability, benchmarking, AI engines, reporting, and storage.

### Public vs. Internal Boundaries
- **Top-level package (`metriva`)**: Remains lightweight in Phase 2 (`__version__`, `__version_info__`); the public `metriva.audit(...)` SDK entry point is reserved for Phase 10.
- **Shared Core Contracts (`metriva.core`)**: Reusable across internal engines and future `cli`, `sdk`, and `local_agent` interface adapters.

See [ADR-001: Shared Core Engine](decisions/ADR-001-shared-core-engine.md), [Core Domain Models](core-domain-models.md), [Configuration Reference](configuration-reference.md), and [Error Handling & Logging](error-handling.md).

---

## 4. Model Adapter Layer (`metriva.adapters`)

Machine learning frameworks vary widely in serialization formats, input tensor expectations, and prediction APIs. The Adapter layer isolates framework specifics behind a unified contract implemented in Phase 3:

- **Unified Adapter Interface (`BaseModelAdapter`, `ModelCapabilities`)**: Standardizes runtime capability inspection (`predict`, `predict_proba`, `decision_function`, `feature_importance`, `feature_names`, `metadata_inspection`, `batch_inference`, `serialization`, `native_loading`), metadata extraction (`ModelMetadata`), and normalized inference.
- **Registry & Framework Detection (`AdapterRegistry`, `detect_framework_hints_from_object`)**: Automatically identifies in-memory model objects across `scikit-learn`, `XGBoost`, `LightGBM`, `PyTorch`, `TensorFlow/Keras`, and `ONNX Runtime` while supporting explicit disambiguation and custom user adapters (`CustomModelAdapter`).
- **Optional Framework Dependencies**: Each framework adapter lives behind optional extras (`sklearn`, `xgboost`, `lightgbm`, `pytorch`, `tensorflow`, `onnx`, `all`) so the base MetrivaAI installation remains lightweight.
- **Safe Artifact Inspection (`inspect_artifact`)**: Inspects file readability, size, extensions, and header magic bytes without deserializing untrusted binaries; hardened sandboxed loading remains planned in `metriva.security`.

See [Model Adapter Architecture](model-adapter-architecture.md), [Supported Frameworks](supported-frameworks.md), [Custom Adapter Guide](custom-adapter-guide.md), and [Artifact Format Support](artifact-format-support.md).

---

## 5. Evaluation & Testing Modules

Each analytical capability is isolated into a focused package so modules remain small, testable, and free of circular dependencies:

| Module | Responsibility |
| --- | --- |
| `metriva.data_quality` | **Implemented (Phase 5)** — `DataQualityEngine`, dataset profiling, missingness analysis, duplicate row/column detection, IQR/Z-score/MAD outlier detection, class imbalance checks, feature correlation/collinearity, 5-part data-leakage detection, and weighted `DataQualityScore`. See [Data Quality & Leakage Detection](data-quality-and-leakage.md). |
| `metriva.evaluation` | **Implemented (Phase 4)** — `EvaluationEngine`, `MetricRegistry`, classification (binary/multiclass/multilabel + confusion matrix), regression, clustering, and probability/calibration (ECE, Brier, Log Loss) evaluation producing JSON-safe `EvaluationResult`. See [Evaluation Engine](evaluation-engine.md). |
| `metriva.robustness` | **Implemented (Phase 6)** — `RobustnessEngine`, `PerturbationAnalyzer`, controlled numerical/categorical/missing/scaling/shift scenarios, prediction consistency, probability shift, and `0-100` robustness scoring. See [Advanced Model Testing](advanced-model-testing.md). |
| `metriva.drift` | **Implemented (Phase 6)** — `DriftDetectionEngine` for data, prediction, and labeled concept drift using PSI, KS two-sample, Chi-square, Jensen-Shannon divergence, and multiple-comparison adjustment. See [Advanced Model Testing](advanced-model-testing.md). |
| `metriva.explainability` | **Implemented (Phase 6)** — `ExplainabilityEngine` for permutation importance, perturbation sensitivity, model-native importance, local occlusion explanations, and optional SHAP. See [Advanced Model Testing](advanced-model-testing.md). |
| `metriva.generalization` | **Implemented (Phase 9)** — `GeneralizationEngine` detecting overfitting, underfitting, good generalization, high variance, generalization gaps, learning curves, candidate causes, and recommendations. See [Overfitting & Underfitting Detection](generalization-analysis.md). |
| `metriva.benchmarking` | **Implemented (Phase 10 & 13)** — Core warm-up separated single/batch latency (`mean`, `median`, `std`, `min`, `max`, `p50`, `p90`, `p95`, `p99`, `cold_start_ms`), throughput, environment snapshots, and process memory/GPU telemetry. |
| `metriva.deployment` | **Implemented (Phase 13)** — `DeploymentReadinessEngine` extending `BenchmarkEngine` with multi-batch sweep scaling, CPU/RSS/tracemalloc/GPU profiling, opt-in bounded concurrency testing, safe non-deserializing artifact inspection, offline environment compatibility, hard/soft deployment constraints, 7-dimension `readiness_score`, bottleneck detection, and operational recommendations. See [Deployment Readiness](deployment-readiness.md). |

---

## 6. AI Engines (`metriva.ai`)

MetrivaAI separates AI assistance into two distinct, accountable components:

### 6.1 AI Recommendation Engine
- Consumes structured evidence produced by `evaluation`, `data_quality`, `robustness`, `drift`, `explainability`, and `benchmarking`.
- Diagnoses concrete failure modes (e.g., severe minority-class recall drop, uncalibrated probabilities, high sensitivity to feature noise, suspected target leakage, covariate shift on top features).
- Produces prioritized, traceable recommendations linked to the underlying observed metrics and slices.

### 6.2 AI Optimization Engine
- Translates selected recommendations into **controlled experiments** (e.g., threshold calibration, feature preprocessing adjustments, hyperparameter search spaces, sample reweighting, or regularization sweeps).
- Trains/evaluates candidate variants under strict holdout/cross-validation discipline and compares every candidate against the baseline via `metriva.benchmarking`.
- **No Guaranteed Accuracy Promises**: Optimization outcomes depend on data signal, model family, and constraints. MetrivaAI never promises guaranteed accuracy gains; if no candidate improves upon baseline criteria without violating constraints, it explicitly reports that the baseline remains preferred.

---

## 7. Reporting, Storage, Security & Local Agent

### 7.1 Reporting (`metriva.reporting`)
- Converts Core Engine results into deterministic, versioned artifacts:
  - Machine-readable JSON audit bundles
  - Human-readable Markdown and HTML summary reports
  - Side-by-side candidate comparison tables

### 7.2 Local Storage (`metriva.storage`)
- Stores run histories, configuration snapshots, metric payloads, report artifacts, and candidate checkpoints locally (e.g., `.metriva/` workspace directory or user-configured local path).
- Tracks provenance (dataset hash, model hash, seed, package versions) for reproducibility.

### 7.3 Security (`metriva.security`)
- Enforces path traversal protection, untrusted deserialization policies (e.g., pickle warnings/restrictions vs. safer formats like ONNX/safetensors), subprocess/container isolation hooks, and secret redaction in logs/reports.
- See [docs/security.md](security.md) for full threat modeling.

### 7.4 MetrivaAI Local Agent (`metriva.local_agent`)
- A lightweight local daemon/service running on the developer's machine (`127.0.0.1`).
- Allows the browser-based Web Platform to run jobs **locally** on user hardware without uploading raw datasets or proprietary weights to external compute clusters.
- Enforces origin checks, short-lived pairing/session tokens, scoped workspace permissions, and job status streaming.

---

## 8. End-to-End Data Flow

```mermaid
sequenceDiagram
    participant User as User (CLI / SDK / Web UI)
    participant Entry as Interface Layer (CLI / SDK / Local Agent)
    participant Core as Core Engine Orchestrator
    participant Sec as Security & Adapter
    participant Audit as Evaluation & Testing Modules
    participant AI as AI Recommendation & Optimization
    participant Store as Storage & Reporting

    User->>Entry: Submit model, dataset, & audit config
    Entry->>Core: Normalized JobRequest
    Core->>Sec: Validate paths, policy, & load model via Adapter
    Sec-->>Core: Validated ModelAdapter + DataContext
    Core->>Audit: Run data_quality, evaluation, robustness, drift, explainability
    Audit-->>Core: Structured AuditFindings
    Core->>AI: Diagnose findings -> Recommendations
    opt Controlled Optimization Requested
        AI->>Audit: Execute & benchmark candidate experiments
        Audit-->>AI: Candidate vs. Baseline BenchmarkResult
    end
    AI-->>Core: Prioritized Recommendations + Validated Candidates
    Core->>Store: Persist run artifacts & generate reports
    Store-->>Entry: Typed JobResult + Report Paths
    Entry-->>User: Display summary / return SDK object / render Web dashboard
```
